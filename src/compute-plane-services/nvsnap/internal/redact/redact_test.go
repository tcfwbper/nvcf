// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package redact

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
)

// fake joins parts: a synthetic secret, built from parts so that secret
// scanners do not flag the test.
func fake(parts ...string) string { return strings.Join(parts, "") }

// redacted is what String must make of each input; each output is also
// checked to be a fixed point of String.
var redacted = []struct{ name, in, want string }{
	// URLs keep scheme, host and path.
	{"signed url query", fake("get https://acct.blob.core.windows.net/c/b.tar?sv=2022-11-02&sig=", "abc%2Bdef", " failed"), "get https://acct.blob.core.windows.net/c/b.tar?[REDACTED] failed"},
	{"url fragment", fake("s3://bucket/key#", "frag"), "s3://bucket/key?[REDACTED]"},
	{"url userinfo", fake("https://user:", "pa55", "@host.example:8443/p"), "https://[REDACTED]@host.example:8443/p"},
	{"url token userinfo", fake("git clone https://", "ghtok", "@github.com/o/r.git"), "git clone https://[REDACTED]@github.com/o/r.git"},
	{"url userinfo and query", fake("https://u:", "pw", "@h/p?sig=", "x"), "https://[REDACTED]@h/p?[REDACTED]"},
	// Authorization, Cookie, Bearer, Basic.
	{"authorization header", fake("Authorization: Bearer ", "abc.def"), "Authorization: [REDACTED]"},
	{"proxy authorization", fake("curl -H 'Proxy-Authorization: Basic ", "QQ"), "curl -H 'Proxy-Authorization: [REDACTED]"},
	{"cookie", fake("Cookie: route=node1; sessionid=", "opaque"), "Cookie: [REDACTED]"},
	{"set-cookie", fake("set-cookie: sid=", "abc, Path=/; HttpOnly"), "set-cookie: [REDACTED]"},
	{"bare bearer", fake("calling with bearer ", "abcdef0123456789xyz"), "calling with bearer [REDACTED]"},
	{"basic", fake("auth Basic ", "abc123 sent"), "auth Basic [REDACTED] sent"},
	{"quoted bearer", fake(`{"Authorization": "Bearer `, `abc", "level": "info"}`), `{"Authorization": "[REDACTED]", "level": "info"}`},
	// Quoted header keys (JSON, a Python dict): the whole quoted value, and
	// not the next field.
	{"quoted authorization", fake(`{"Authorization":"`, `Token abc123","level":"info"}`), `{"Authorization":"[REDACTED]","level":"info"}`},
	{"quoted cookie", fake(`{"Cookie": "route=n1; sid=`, `opaque", "level": "info"}`), `{"Cookie": "[REDACTED]", "level": "info"}`},
	{"single quoted set-cookie", fake(`{'set-cookie': 'sid=`, `abc; Path=/', 'x': 1}`), `{'set-cookie': '[REDACTED]', 'x': 1}`},
	{"quoted escaped quote", fake(`{"proxy-authorization":"a\"`, `BETA","n":2}`), `{"proxy-authorization":"[REDACTED]","n":2}`},
	{"quoted key bare value", fake(`"Authorization": `, `abc def`), `"Authorization": [REDACTED]`},
	// Keys that name a secret: bare, quoted, with escaped quotes.
	{"env token", fake("HF_TOKEN=", "hfsecret"), "HF_TOKEN=[REDACTED]"},
	{"env api key", fake("NGC_API_KEY=", "k123"), "NGC_API_KEY=[REDACTED]"},
	{"aws secret", fake("AWS_SECRET_ACCESS_KEY=", "wJalrXUtnFEMI"), "AWS_SECRET_ACCESS_KEY=[REDACTED]"},
	{"azure account key", fake("AccountKey=", "base64==;EndpointSuffix=x"), "AccountKey=[REDACTED];EndpointSuffix=x"},
	{"yaml api-key", fake("api-key: ", "s3cr3tvalue"), "api-key: [REDACTED]"},
	{"flag", fake("docker login --password=", "hunter2x reg.io"), "docker login --password=[REDACTED] reg.io"},
	{"json", fake(`{"password": "`, `hunter2", "user": "me"}`), `{"password": "[REDACTED]", "user": "me"}`},
	{"json escaped quote", fake(`{"password":"alpha\"`, `BETA12345","user":"me"}`), `{"password":"[REDACTED]","user":"me"}`},
	{"escaped key, plain quotes", fake(`{\"password\":"head,`, `QzTail77","status":"failed"}`), `{\"password\":"[REDACTED]","status":"failed"}`},
	{"URL and email in separate fields", `{\"token\":"https://host","email":"me@example.com"}`, `{\"token\":"[REDACTED]","email":"me@example.com"}`},
	{"escaped key, single quotes", fake(`{\"token\":'it''s,`, `QzTail77','user':'me'}`), `{\"token\":'[REDACTED]','user':'me'}`},
	{"single quoted", fake("password='one two,", "three' next"), "password='[REDACTED]' next"},
	{"single escaped quote", fake(`client_secret: 'alpha\'`, `BETA' next`), `client_secret: '[REDACTED]' next`},
	{"unclosed quote", fake(`failed password="`, "alpha bravo"), `failed password="[REDACTED]"`},
	{"bare backslash", fake("password=", `alpha\bravo next`), "password=[REDACTED] next"},
	// Private keys and known token shapes.
	{"pem", fake("-----BEGIN RSA PRIVATE", " KEY-----\nMII\n-----END RSA PRIVATE KEY-----\nx"), "[REDACTED]\nx"},
	{"pem cut off", fake("-----BEGIN PRIVATE", " KEY-----\nMIIEow cut off"), "[REDACTED]"},
	{"hf", fake("got hf_", "abcdefghijklmnopqrstuvwxyz0123"), "got [REDACTED]"},
	{"github", fake("leaked ghp_", "abcdefghijklmnopqrstuvwxyz0123", " here"), "leaked [REDACTED] here"},
	{"nvapi", fake("key nvapi-", "AbCdEfGhIjKlMnOpQrStUvWxYz012345"), "key [REDACTED]"},
	{"aws key id", fake("aws AKIA", "ABCDEFGHIJKLMNOP", " key"), "aws [REDACTED] key"},
	{"jwt", fake("jwt eyJ", "hbGciOiJIUzI1NiJ9", ".eyJ", "zdWIiOiIxIn0", ".abcdefghijklmnop"), "jwt [REDACTED]"},
}

// benign is text an inference engine or nvsnap logs that names no
// secret: String leaves it as it is.
var benign = []string{
	"max_num_batched_tokens=8192 max_tokens: 512",
	"RuntimeError: CUDA error: out of memory",
	"INFO 12-03 10:00:00 Loading weights took 41.2 s",
	"liveness http /health:8000 period=10s",
	"run basic health check",
	"see https://docs.example.com/a/b.html.",
	"https://registry.example/v2/@scope/pkg",
	"step 12/40 done\n-----END CERTIFICATE-----",
	"bypass=true compass=n tokens=4",
	"criu: Error (criu/cr-dump.c:2093): Dumping FAILED.",
	"",
}

func TestString(t *testing.T) {
	for _, c := range redacted {
		t.Run(c.name, func(t *testing.T) {
			got := String(c.in)
			if got != c.want {
				t.Errorf("String(%q) = %q, want %q", c.in, got, c.want)
			}
			if again := String(got); again != got {
				t.Errorf("String is not idempotent on %q: %q", got, again)
			}
		})
	}
}

func TestStringLeavesBenignText(t *testing.T) {
	for _, in := range benign {
		if got := String(in); got != in {
			t.Errorf("String(%q) = %q, want it as it was", in, got)
		}
	}
}

// plant is a secret FuzzString puts after any text: whatever came before,
// String must remove it.
const plant = "QzPlanted42"

// FuzzString holds, for any text: String does not panic, is idempotent,
// and removes a password planted after the text.
func FuzzString(f *testing.F) {
	for _, c := range redacted {
		f.Add(c.in)
	}
	for _, in := range benign {
		f.Add(in)
	}
	f.Add(`token="a\`)
	f.Add("https://u:p@h/p?q=1#f Authorization: x\n")
	f.Fuzz(func(t *testing.T, s string) {
		out := String(s)
		if again := String(out); again != out {
			t.Fatalf("String(%q) = %q, and again %q", s, out, again)
		}
		if strings.Contains(s, plant) {
			return
		}
		if got := String(s + " password=" + plant); strings.Contains(got, plant) {
			t.Fatalf("String kept the planted password after %q: %q", s, got)
		}
	})
}

func TestSetIdentityForTesting(t *testing.T) {
	in := fake("HF_TOKEN=", "hfsecret")
	restore := SetIdentityForTesting()
	if got := String(in); got != in {
		t.Errorf("String under identity = %q, want its input", got)
	}
	restore()
	if got := String(in); got != "HF_TOKEN=[REDACTED]" {
		t.Errorf("String after restore = %q, want it redacted", got)
	}
}

func TestWriter(t *testing.T) {
	var buf bytes.Buffer
	n, err := fmt.Fprintf(Writer(&buf), "invalid value %q for flag -qps\n", fake("https://h/p?sig=", "FLAGSIG"))
	if err != nil || n == 0 || strings.Contains(buf.String(), "FLAGSIG") || !strings.Contains(buf.String(), "invalid value") {
		t.Errorf("Writer wrote %q (%d, %v)", buf.String(), n, err)
	}
}

// Install redacts the message and every field before any other hook or
// the formatter sees them, and leaves the caller's entry as it was.
func TestInstall(t *testing.T) {
	secret := fake("https://h/p?sig=", "SIGVALUE")
	for name, f := range map[string]logrus.Formatter{"text": &logrus.TextFormatter{}, "json": &logrus.JSONFormatter{}} {
		t.Run(name, func(t *testing.T) {
			var buf bytes.Buffer
			l := logrus.New()
			l.SetOutput(&buf)
			l.SetFormatter(f)
			seen := &captureHook{}
			l.AddHook(seen)
			Install(l)
			Install(l)
			if n := len(l.Hooks[logrus.InfoLevel]); n != 2 {
				t.Errorf("Install twice left %d hooks, want 2", n)
			}
			err := errors.New(secret)
			e := l.WithField("url", secret).WithError(err).WithField("list", []string{secret}).WithField("n", 3)
			e.Warn("msg " + secret)
			if !seen.ran {
				t.Fatal("the hook added before Install did not run")
			}
			if strings.Contains(buf.String(), "SIGVALUE") || strings.Contains(seen.got, "SIGVALUE") {
				t.Errorf("leaked: out %s; hook %s", buf.String(), seen.got)
			}
			if !strings.Contains(buf.String(), "https://h/p?[REDACTED]") {
				t.Errorf("out %s", buf.String())
			}
			if e.Data["url"] != secret || e.Data[logrus.ErrorKey] != err || e.Data["list"].([]string)[0] != secret {
				t.Error("logging changed the caller's entry")
			}
		})
	}
}

// captureHook keeps what a hook sees of an entry.
type captureHook struct {
	ran bool
	got string
}

func (*captureHook) Levels() []logrus.Level { return logrus.AllLevels }
func (h *captureHook) Fire(e *logrus.Entry) error {
	h.ran = true
	h.got += e.Message
	for _, v := range e.Data {
		h.got += fmt.Sprint(v)
	}
	return nil
}

// A field whose name names a secret is replaced whatever its value; text
// is redacted; numbers, booleans and durations stay; anything else is
// replaced by its type.
func TestInstallFields(t *testing.T) {
	type creds struct{ User, Password string }
	var buf bytes.Buffer
	l := NewLogger()
	l.SetOutput(&buf)
	l.SetFormatter(&logrus.JSONFormatter{})
	l.WithFields(logrus.Fields{
		"password": "QzPlainPw", "hfToken": "QzPlainHf", "api_key": 4242, "auth": "QzAuthField",
		"body":   []byte(fake("token=", "QzBytes")),
		"cfg":    creds{"admin", "QzStructPw"},
		"cfgPtr": &creds{"admin", "QzPtrPw"},
		"m":      map[string]any{"k": "QzMapVal"},
		"key":    "cachekey1", "overlayKey": "ovk", "max_tokens": 512,
		"n": 3, "d": time.Second, "ok": true, "names": []string{"a", "b"},
	}).Info("x")
	out := buf.String()
	for _, leak := range []string{"QzPlainPw", "QzPlainHf", "4242", "QzAuthField", "QzBytes", "QzStructPw", "QzPtrPw", "QzMapVal"} {
		if strings.Contains(out, leak) {
			t.Errorf("logged %s: %s", leak, out)
		}
	}
	for _, kept := range []string{`"body":"token=[REDACTED]"`, `"key":"cachekey1"`, `"overlayKey":"ovk"`, `"max_tokens":512`, `"n":3`, `"ok":true`, `"names":["a","b"]`, `"d":1000000000`} {
		if !strings.Contains(out, kept) {
			t.Errorf("lost %s: %s", kept, out)
		}
	}
}

type nilErr struct{ msg string }

func (e *nilErr) Error() string { return e.msg }

// A typed-nil error does not panic the logger, whatever its formatter.
func TestValueTypedNil(t *testing.T) {
	for name, f := range map[string]logrus.Formatter{
		"text": &logrus.TextFormatter{DisableColors: true},
		"json": &logrus.JSONFormatter{},
	} {
		t.Run(name, func(t *testing.T) {
			var e *nilErr
			var buf bytes.Buffer
			l := NewLogger()
			l.SetOutput(&buf)
			l.SetFormatter(f)
			l.WithField("field", e).WithError(e).Info("x")
			// JSON escapes < and >.
			if out := strings.NewReplacer(`\u003c`, "<", `\u003e`, ">").Replace(buf.String()); strings.Count(out, "<nil>") != 2 {
				t.Errorf("a typed-nil error is not logged as <nil>: %s", buf.String())
			}
		})
	}
	if got := Value(errors.New("open " + fake("https://h/p?sig=", "abc"))); got != "open https://h/p?[REDACTED]" {
		t.Errorf("Value(error) = %#v, want its redacted text", got)
	}
}

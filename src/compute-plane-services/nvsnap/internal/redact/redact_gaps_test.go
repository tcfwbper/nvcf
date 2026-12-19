// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package redact

import (
	"bytes"
	"errors"
	"fmt"
	"net/url"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	"sigs.k8s.io/yaml"
)

// canary is the secret each gap case plants: built from parts so that
// secret scanners do not flag the test.
var canary = fake("CANARY", "SECRET", "77")

// gaps are text with a secret in a syntax the redactor once missed: a
// flag's value after a space, a URL password holding "@", and YAML values
// behind an anchor or a tag, with ” escapes, or in a block scalar.
var gaps = []struct{ name, in string }{
	{"flag password, space", "exec: tool login --password " + canary + " --user x"},
	{"flag token, space", "exec: tool --token " + canary},
	{"flag password, =", "exec: tool login --password=" + canary + " --user x"},
	{"flag token, =", "exec: tool --token=" + canary},
	{"flag api key, space", "exec: tool --api-key " + canary},
	{"url password with @", "url: https://u:p@ss" + canary + "@host/x"},
	{"escaped key, quoted comma", `{\"password\": "a\",` + canary + `", "status": "failed"}`},
	{"yaml anchor", "api_key: &k " + canary + "\nother: *k\n"},
	{"yaml tag", "password: !!str " + canary + "\n"},
	{"yaml anchor and tag", "token: &t !!str " + canary + "\n"},
	{"yaml '' escape", "password: 'it''s " + canary + "'\n"},
	{"yaml literal block", "password: |\n  " + canary + "\n  more\nuser: me\n"},
	{"yaml folded block", "token: >-\n  " + canary + "\nuser: me\n"},
	{"yaml nested block", "db:\n  password: |+\n    " + canary + "\n\n    x\n  user: me\n"},
	{"yaml account key", "account_key: " + canary + "\n"},
	{"yaml cookies", "cookies: " + canary + "\n"},
	{"flag value starting with -", "tool --password -" + canary + " --user bob"},
	{"flag value starting with --", "tool --token --" + canary},
	{"secret flag after a secret flag", "tool --password --token " + canary},
	{"two secret flags, then the value", "tool --a-token --b-password " + canary + " --user bob"},
	{"secret flag after a secret flag, quoted", "tool --password --token \"two " + canary + "\""},
	{"secret flag after a secret flag, single quoted", "tool --password --token 'it''s " + canary + "'"},
	{"secret flag after a secret flag, across lines", "tool --password\n--token\n" + canary + "\n"},
	{"quoted secret flag", "exec: \"--password " + canary + "\""},
	{"single-quoted secret flag", "exec: '--token " + canary + "'"},
	{"secret flag in a JSON array", `args: ["--api-key", "` + canary + `"]`},
	{"secret flag in a flow sequence", "args: [--password, " + canary + "]"},
	{"secret flag in compact JSON", `args: ["--password","` + canary + `"]`},
	{"secret flag in a compact flow sequence", "args: [--token," + canary + "]"},
	{"double-quoted key, literal block", "\"api_key\": |-\n  " + canary + "\nuser: me\n"},
	{"single-quoted key, folded block", "'password': >\n  " + canary + "\nuser: me\n"},
	{"flag =, comma in the value", "exec: tool --password=a," + canary + " --user x"},
	{"flag =, semicolon in the value", "exec: tool --token=a;" + canary + " --user x"},
	{"flag =, ampersand in the value", "exec: tool --token=a&" + canary + " --user x"},
	{"secret flag in parentheses", "(--token " + canary + ")"},
}

// crlf is each gap case with CRLF line ends, as Windows-made or
// HTTP-carried YAML has them: every rule treats "\r\n" as "\n".
func crlf() []struct{ name, in string } {
	var out []struct{ name, in string }
	for _, c := range gaps {
		if strings.Contains(c.in, "\n") {
			out = append(out, struct{ name, in string }{c.name + ", CRLF", strings.ReplaceAll(c.in, "\n", "\r\n")})
		}
	}
	return out
}

// The redacted text holds no canary, and neither does what a real
// parser makes of it (YAML, and a URL's password) nor what logrus writes,
// in its text and JSON formats, of the text as the message and as a field.
func TestStringGaps(t *testing.T) {
	for _, c := range append(gaps, crlf()...) {
		t.Run(c.name, func(t *testing.T) {
			out := String(c.in)
			if strings.Contains(out, canary) {
				t.Errorf("String(%q) = %q: the secret is still there", c.in, out)
			}
			if again := String(out); again != out {
				t.Errorf("String is not idempotent on %q: %q", out, again)
			}
			var parsed map[string]any
			if err := yaml.Unmarshal([]byte(c.in), &parsed); err == nil {
				if err := yaml.Unmarshal([]byte(out), &parsed); err != nil {
					t.Errorf("the redacted YAML %q does not parse: %v", out, err)
				} else if b, _ := yaml.Marshal(parsed); bytes.Contains(b, []byte(canary)) {
					t.Errorf("the redacted YAML parses to %s", b)
				}
			}
			if i := strings.Index(out, "https://"); i >= 0 {
				raw := strings.Fields(out[i:])[0]
				if u, err := url.Parse(raw); err == nil && u.User != nil {
					if p, _ := u.User.Password(); strings.Contains(p+u.User.Username()+u.Host, canary) {
						t.Errorf("url.Parse(%q): user %q, host %q", raw, u.User, u.Host)
					}
				}
			}
			for _, f := range []logrus.Formatter{&logrus.TextFormatter{DisableColors: true}, &logrus.JSONFormatter{}} {
				l := NewLogger()
				var buf bytes.Buffer
				l.SetOutput(&buf)
				l.SetFormatter(f)
				l.WithField("detail", c.in).Info(c.in)
				if strings.Contains(buf.String(), canary) {
					t.Errorf("logrus %T wrote the secret: %s", f, buf.String())
				}
			}
		})
	}
}

// The key names the redactor takes for a secret are one list, in every
// syntax: a key's value in text (key: v, key=v), a flag's (--key v), a
// YAML block scalar's, and a logrus field's.
func TestSecretNamesOneListInEverySyntax(t *testing.T) {
	for _, k := range []string{"token", "secret", "secrets", "password", "passwd", "passphrase", "pwd", "credential",
		"credentials", "auth", "auths", "authorization", "cookie", "cookies", "api_key", "api-key", "apikeys",
		"access_key", "account_key", "account-key", "private_key", "secret_key", "signature"} {
		if !SecretName(k) {
			t.Errorf("field %q is not taken for a secret", k)
		}
		for _, in := range []string{k + ": " + canary, k + "=" + canary, "--" + k + " " + canary, "--" + k + " -" + canary,
			k + ": |\n  " + canary + "\n", k + ": |\r\n  " + canary + "\r\n"} {
			if out := String(in); strings.Contains(out, canary) {
				t.Errorf("String(%q) = %q", in, out)
			}
		}
	}
}

// Every rule treats a CRLF line end as LF: each case of the table with a
// line break redacts the same with "\r\n", and a header, a key and a flag
// at a CRLF line's end stop at its "\r".
func TestStringCRLFLikeLF(t *testing.T) {
	n := 0
	for _, c := range redacted {
		if !strings.Contains(c.in, "\n") {
			continue
		}
		n++
		in, want := strings.ReplaceAll(c.in, "\n", "\r\n"), strings.ReplaceAll(c.want, "\n", "\r\n")
		if got := String(in); got != want {
			t.Errorf("%s: String(%q) = %q, want %q", c.name, in, got, want)
		}
	}
	for in, want := range map[string]string{
		"Cookie: sid=" + canary + "\r\nnext: 1\r\n":                   "Cookie: [REDACTED]\r\nnext: 1\r\n",
		"password: " + canary + "\r\nuser: bob\r\n":                   "password: [REDACTED]\r\nuser: bob\r\n",
		"tool --token " + canary + "\r\nnext line\r\n":                "tool --token [REDACTED]\r\nnext line\r\n",
		"password: |\r\n  " + canary + "\r\n\r\n  x\r\nuser: bob\r\n": "password: [REDACTED]\r\nuser: bob\r\n",
	} {
		n++
		if got := String(in); got != want {
			t.Errorf("String(%q) = %q, want %q", in, got, want)
		}
	}
	if n < 5 {
		t.Fatalf("only %d CRLF cases", n)
	}
}

// A flag that names a secret masks the next token, unless that token is
// itself a flag that names a secret: that flag keeps its name and masks
// its own value. A value starting with "-" is masked; a following flag
// that names no secret is masked too (--password --user), as accepted.
func TestFlagValues(t *testing.T) {
	for in, want := range map[string]string{
		"tool --password --token " + canary:                     "tool --password --token [REDACTED]",
		"tool --a-token --b-password " + canary + " --user bob": "tool --a-token --b-password [REDACTED] --user bob",
		"tool --password -" + canary + " --user bob":            "tool --password [REDACTED] --user bob",
		"tool --password --user bob":                            "tool --password [REDACTED] bob",
		"tool --password \"a " + canary + "\" next":             "tool --password \"[REDACTED]\" next",
		"tool --token 'it''s " + canary + "' next":              "tool --token '[REDACTED]' next",
		"tool --password\r\n--token\r\n" + canary + "\r\n":      "tool --password\r\n--token\r\n[REDACTED]\r\n",
		"tool --password x --token y":                           "tool --password [REDACTED] --token [REDACTED]",
		"tool --password":                                       "tool --password",
		"exec: \"--password " + canary + "\"":                   "exec: \"--password [REDACTED]\"",
		`args: ["--api-key", "` + canary + `"]`:                 `args: ["--api-key", "[REDACTED]"]`,
		"tool --token \"--password abc\" next":                  "tool --token \"[REDACTED]\" next",
		`["--password","` + canary + `"]`:                       `["--password","[REDACTED]"]`,
		"tool --password a,b next":                              "tool --password [REDACTED] next",
		"tool --password=a," + canary + " next":                 "tool --password=[REDACTED] next",
		"tool --token=\"a," + canary + "\" next":                "tool --token=\"[REDACTED]\" next",
		"tool --token '--password abc' next":                    "tool --token '[REDACTED]' next",
		"--max-tokens 4096 --tokenizer meta/llama":              "--max-tokens 4096 --tokenizer meta/llama",
	} {
		if got := String(in); got != want {
			t.Errorf("String(%q) = %q, want %q", in, got, want)
		}
	}
}

// A []string field keeps argument boundaries: the element after a secret
// flag is that flag's value, whatever it holds.
func TestValueSliceFlagValue(t *testing.T) {
	in := []string{"tool", "--password", "a," + canary, "--user", "bob", `"--token"`, canary}
	got := Value(in).([]string)
	want := []string{"tool", "--password", Mark, "--user", "bob", `"--token"`, Mark}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("Value(%q) = %q, want %q", in, got, want)
	}
}

func TestLoggerPreservesSecretArgumentBoundaries(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   any
	}{
		{"argv", []string{"--token=x " + canary, "--user", "alice"}},
		{"argv empty equals", []string{"--token=", canary}},
		{"spaced assignment after flag", "--no-auth password = " + canary},
		{"separated quoted flow flag", "[ --token=\n \"--token\", \"" + canary + "\"]"},
		{"padded argv flag", []string{" --token\n", canary}},
		{"flag after equals", "x=--token " + canary},
		{"flag after colon", "args:--token " + canary},
		{"argv empty colon", []string{"--password:", canary}},
		{"array empty equals", `["--token=", "` + canary + `"]`},
		{"flow empty equals", "args: [--token=, " + canary + "]"},
		{"array assignment", `args=["--password","` + canary + `"]`},
		{"space in quoted equals", `args: ["--token=x ` + canary + `","safe"]`},
		{"two flags compact", `args: ["--token=x,y","--api-key", "` + canary + `"]`},
		{"quoted flags adjacent", `args: ["--password","--token","` + canary + `"]`},
		{"empty equals before flag", "tool --password= --token " + canary},
		{"space after equals", "tool --token= " + canary},
		{"spaced equals", "tool --token = 'x " + canary + "'"},
		{"spaced colon", "tool --password : " + canary},
		{"adjacent colon", "tool --password --api-key: " + canary},
		{"header colon", "tool --cookie: a; " + canary},
		{"quoted flag suffix", "tool \"--password=x\"" + canary},
		{"secret flow list", "values: {password: [a, " + canary + "]}"},
		{"marker prefix", "tool --password " + Mark + canary},
		{"flow sequence", "args: [--password=a, --api-key, " + canary + "]"},
		{"compact equals", "args: [--token=x,--api-key, " + canary + "]"},
		{"compact separate", "args: [--token, x,--api-key, " + canary + "]"},
		{"compact headers", "args: [--cookie=x,--authorization, " + canary + "]"},
		{"adjacent flow flags", "args: [--token, --cookie, " + canary + "]"},
		{"plain flow value", "args: [--token, x y " + canary + "]"},
		{"plain flow equals", "args: [tool, --token=x y " + canary + "]"},
		{"adjacent equals", "tool --password --api-key=\"hello " + canary + "\""},
		{"concatenated quotes", "tool --token 'a'\"b\"'" + canary + "'"},
		{"quoted suffix", "tool --password=\"a\"" + canary},
		{"secret mapping", "password: {x: " + canary + "}"},
		{"plain flow mapping", "values: {password: a b " + canary + "}"},
		{"quoted key in list", "items:\n-   \"api_key\": |-\n      " + canary + "\n"},
		{"plain scalar", "password: x," + canary + "\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, f := range []logrus.Formatter{&logrus.TextFormatter{DisableColors: true}, &logrus.JSONFormatter{}} {
				l := NewLogger()
				var buf bytes.Buffer
				l.SetOutput(&buf)
				l.SetFormatter(f)
				l.WithField("detail", tc.in).Info("diagnostic")
				if strings.Contains(buf.String(), canary) || !strings.Contains(buf.String(), Mark) {
					t.Errorf("logrus %T wrote %s", f, buf.String())
				}
			}
		})
	}
}

// A flag whose name is also a header is still an argument. A header
// ends at the newline, but a quoted argument can continue on the next
// line, and a JSON list can have more elements after the argument.
func TestHeaderNamedFlags(t *testing.T) {
	for _, name := range []string{"cookie", "set-cookie", "authorization", "proxy-authorization"} {
		for _, prefix := range []string{"-", "--"} {
			flag := prefix + name + "="
			for in, want := range map[string]string{
				"tool " + flag + "'x\n" + canary + "' end":    "tool " + flag + "'[REDACTED]' end",
				`["` + flag + canary + `","safe"]`:            `["` + flag + `[REDACTED]","safe"]`,
				`["` + prefix + name + `:","` + canary + `"]`: `["` + prefix + name + `:[REDACTED]","[REDACTED]"]`,
			} {
				if got := String(in); got != want {
					t.Errorf("String(%q) = %q, want %q", in, got, want)
				}
			}
		}
		in := "X-" + name + ": opaque " + canary + "; suffix=" + canary
		if got := String(in); strings.Contains(got, canary) {
			t.Errorf("header %q leaked in %q", name, got)
		}
	}
}

// Auth schemes can precede flags, and punctuation is part of an
// environment value. Check the text and all three logger entry points.
func TestLoggerMasksCredentialsInCommands(t *testing.T) {
	check := func(in string) {
		t.Helper()
		got := String(in)
		if strings.Contains(got, canary) || !strings.Contains(got, Mark) || String(got) != got {
			t.Errorf("String(%q) = %q, again %q", in, got, String(got))
		}
		for _, f := range []logrus.Formatter{&logrus.TextFormatter{DisableColors: true}, &logrus.JSONFormatter{}} {
			l := NewLogger()
			var buf bytes.Buffer
			l.SetOutput(&buf)
			l.SetFormatter(f)
			l.WithError(errors.New(in)).WithField("cmd", in).WithField(in, "dynamic-key").Info(in)
			if strings.Contains(buf.String(), canary) || strings.Count(buf.String(), Mark) < 3 {
				t.Errorf("logrus %T wrote %s", f, buf.String())
			}
		}
	}
	for _, in := range []string{
		"request failed: X-API-Key: first," + canary,
		`{"env":[{"name":"API_KEY","value":"` + canary + `"}]}`,
		`[{"value":"` + canary + `","key":"HF_TOKEN"}]`,
		"tool --token-type Bearer --token " + canary,
		"tool --auth-type Basic --password " + canary,
		"--auth bearer --token " + canary,
		"Bearer\n--api-key " + canary,
		"Basic -password='" + canary + "'",
		"Bearer --token=a," + canary,
		"Bearer DB_PASSWORD=&" + canary,
		"--auth Bearer " + canary,
		"--auth=Basic " + canary,
		"Bearer -" + canary,
		"--password " + canary + "token=value",
		"--auth Bearer --" + canary + "token",
		"--token=Basic " + canary + "TOKEN=",
		"Bearer --" + canary + "token",
		"Basic " + canary + "TOKEN=",
		"X=1;DB_PASSWORD=a;" + canary,
		"X=1&HF_TOKEN=&" + canary,
		"{HF_TOKEN=&" + canary + "}",
		"`--token " + canary + "`",
		"{--password " + canary + "}",
		"--no-auth [--token=, " + canary + "]",
		"--password= [--token=, " + canary + "]",
		"args: [--token=, --token, " + canary + "]",
		"--set auth.password=a'" + canary,
		"env HF_TOKEN='a'\"" + canary + "\"",
		"export NGC_API_KEY=[REDACTED]" + canary,
		"-e HF_TOKEN=&" + canary + " tool",
		"--env=HF_TOKEN=&" + canary,
	} {
		check(in)
	}
	for _, sep := range []string{"&", ",", ";", "}", "]", "'", "\""} {
		check("DB_PASSWORD=" + sep + canary)
		check("DB_PASSWORD=Ab" + sep + "cd" + canary)
	}
}

// An assignment inside a JSON string ends before the following field.
func TestStringAssignmentInObject(t *testing.T) {
	for _, prefix := range []string{"", "env "} {
		for _, value := range []string{"a;" + canary, "a\\\"" + canary, "&" + canary} {
			in := `{"cmd":"` + prefix + "DB_PASSWORD=" + value + `","status":"failed"}`
			want := `{"cmd":"` + prefix + `DB_PASSWORD=[REDACTED]","status":"failed"}`
			if got := String(in); got != want || String(got) != want {
				t.Errorf("String(%q) = %q, want %q", in, got, want)
			}
		}
	}
}

// Keep the adjacent diagnostic intact at every layer of quoting. An
// embedded quote followed by a comma is still part of the password.
func TestEscapedJSON(t *testing.T) {
	for _, key := range []string{"password", "api_key", "access_token", "Authorization"} {
		for _, value := range []string{canary, `a\", b;&` + canary, canary + `\\`} {
			body := func(v string) string { return `{"user":"me","` + key + `": "` + v + `","status":"failed"}` }
			in, want := body(value), body(Mark)
			for level := 0; level <= 3; level++ {
				if got := String(in); got != want || String(got) != want {
					t.Errorf("level %d, %s got %q, want %q", level, key, got, want)
				}
				in, want = fmt.Sprintf("%q", in), fmt.Sprintf("%q", want)
			}
		}
	}
	for _, in := range []string{
		`{\"token\":\"` + canary + `\",\"password\":\"` + canary + `\"}`,
		`body: {\"password\":\"` + canary + ` & more`,
		`{\"password\":\n  \"` + canary + `\"}`,
		`{\"token\":123` + canary + `}`,
		`{"message":"{\"api-key\":\"` + canary + `\"}","n":3}`,
	} {
		if got := String(in); strings.Contains(got, canary) || !strings.Contains(got, Mark) || String(got) != got {
			t.Errorf("input %q, output %q", in, got)
		}
	}
}

func TestLoggerMasksQuotedJSONErrors(t *testing.T) {
	body := `{"user":"me","password":"` + canary + `","state":"denied"}`
	for _, f := range []logrus.Formatter{&logrus.TextFormatter{DisableColors: true}, &logrus.JSONFormatter{}} {
		l := NewLogger()
		var buf bytes.Buffer
		l.SetOutput(&buf)
		l.SetFormatter(f)
		l.WithError(fmt.Errorf("response %q", body)).WithField("body", fmt.Sprintf("%q", body)).Errorf("reply %q", body)
		if out := buf.String(); strings.Contains(out, canary) || strings.Count(out, Mark) != 3 || strings.Count(out, "denied") != 3 {
			t.Errorf("%T failed to mask only the secret fields", f)
		}
	}
}

func TestTruncatedJSONInsideAnotherField(t *testing.T) {
	// A quoted response may end halfway through a credential. Its
	// closing delimiter belongs to the surrounding log record. Searching
	// past it could consume the next key and leave its value exposed.
	for _, tail := range []string{"", `\\`} {
		line := `{"msg":"{\"token\":\"truncated` + tail + `","password":"a\"` + canary + `","status":"failed"}`
		for depth := 0; depth < 4; depth++ {
			got := String(line + "\nnext event")
			if strings.Contains(got, canary) || strings.Contains(got, "truncated") ||
				!strings.HasSuffix(got, "\nnext event") || String(got) != got {
				t.Errorf("depth %d, tail %q, got %q", depth, tail, got)
			}
			line = fmt.Sprintf("%q", line)
		}
	}
}

func TestMixedQuotedCredentials(t *testing.T) {
	// A complete value ends before the following fields, even if a
	// second credential appears later on the same line.
	in := fake(`{\"token\":"x,y", "status":"failed", \"password\":'https://u:`, `p@host/a,b', "n":2}`)
	want := `{\"token\":"[REDACTED]", "status":"failed", \"password\":'[REDACTED]', "n":2}`
	for depth := 0; depth < 4; depth++ {
		if got := String(in); got != want || String(got) != want {
			t.Errorf("depth %d, got %q, want %q", depth, got, want)
		}
		in, want = fmt.Sprintf("%q", in), fmt.Sprintf("%q", want)
	}

	// With a truncated value, an apparent end quote can be part of
	// another key, a flag argument, URL userinfo or a doubled apostrophe.
	for _, line := range []string{
		`{"msg":"{\"token\":'cut","url":"https://u:p',` + canary + `@host/path"}`,
		`{\"token\":'cut https://u:p',` + canary + `@host/path`,
		`{\"token\":'cut s3://u:p'&test=` + canary + `@host/path`,
		`{\"token\":"cut https://u:p";` + canary + `@host/path`,
		`{\"token\":cut https://u:p,` + canary + `@host/path`,
		`{"msg":"{\"token\":'cut", "detail":"opaque',` + canary + `"}`,
		`{\"token\":"cut, \"password\":"` + canary + `"}`,
		`{\"token\":"cut, password="` + canary + `"}`,
		`{"msg":"{\"token\":'cut","cmd":"--password '` + canary + `'"}`,
		`{"msg":"{\"token\":'cut","cmd":"--api-key a'` + canary + `'"}`,
		`{\"token\":"cut, --password ",` + canary + `"}`,
		`{\"token\":\"cut, password=\"` + canary + `\"}`,
		`{\"token\":'x\''` + canary + `','status':'failed'}`,
		`{\"token\":'x\'',` + canary + `','status':'failed'}`,
		`{\"token\":"cut, --password a",` + canary + `"}`,
		`{\"token\":\"cut, --password a\",` + canary + `\"}`,
		`{\"token\":"cut, "cmd":"--password "` + canary + `""}`,
		`{"msg":"failure: 'token': 'abc''cut","status":400,"ok":false,"password":"a'` + canary + `"}`,
		`{"msg":"failure: 'token': 'cut","password":"a'` + canary + `"}`,
		`{"msg":"{\\'token\\':\\'cut","password":"a\\'` + canary + `"}`,
		`{'msg':'{\"token\":\"cut','password':'a\"` + canary + `'}`,
	} {
		for depth := 0; depth < 4; depth++ {
			got := String(line + "\nnext event")
			if strings.Contains(got, canary) || !strings.HasSuffix(got, "\nnext event") || String(got) != got {
				t.Errorf("depth %d, got %q", depth, got)
			}
			line = fmt.Sprintf("%q", line)
		}
	}
}

// An ambiguous value can hide the beginning of a second credential.
func TestMixedQuotedMultilineArgument(t *testing.T) {
	for _, prefix := range []string{`{\"token\":\"--password\"} tool `, `{\"token\":"cut, tool `} {
		for _, arg := range []string{
			"--cookie='x\n" + canary + "'",
			"--token --password 'x\n" + canary + "'",
			"--token= --cookie 'x\n" + canary + "'",
			"--token=',x,\n" + canary + "'",
			"--password=\",x,\n" + canary + "\"",
			"--api-key \"x\r\n" + canary + "\"",
			"PASSWORD='a\nb\n" + canary + "'",
			"--token='a\nb'" + canary,
			"--token=pre'x\n" + canary + "'",
			"--token='a'\"x\n" + canary + "\"",
			"args: [\"--password\", \"x\n" + canary + "\"]",
		} {
			got := String(prefix + arg + " end\nnext event")
			if strings.Contains(got, canary) || !strings.HasSuffix(got, "\nnext event") || String(got) != got {
				t.Errorf("prefix %q, argument %q: %q", prefix, arg, got)
			}
		}
	}
}

func TestMixedQuotedUnterminatedArgument(t *testing.T) {
	in := `{\"token\":\"--password\"} tool --token='x}` + "\n" + canary
	if got := String(in); strings.Contains(got, canary) {
		t.Errorf("continuation after a brace escaped the mask: %q", got)
	}
}

func TestNonSecretEnv(t *testing.T) {
	const raw = `{"name":"MAX_TOKENS","value":"1024"}`
	if got := String(raw); got != raw {
		t.Errorf("changed safe setting: %q", got)
	}
}

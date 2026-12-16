package main

import (
	"os"
	"path/filepath"
	"testing"
)

// A relative link that leaves its compile cache keeps the meaning it had
// in the cachedir: the generation moves the caches behind a link of their
// own, so the seed writes the place the kernel resolved it to at capture,
// as an absolute path. One inside the caches is written as the consumer
// path it resolved to, which reaches the seeded copy.
func TestS4RelativePluginLinkStillReadsAfterTheSeed(t *testing.T) {
	const tc = "cache/.triton/cache"
	live := filepath.Join(t.TempDir(), "cachedir")
	writeTree(t, live, map[string]string{"cache/.triton/runtime/plugin.py": "module", tc + "/x/k.so": "kernel"})
	link := filepath.Join(live, tc, "x", "plugin.py")
	if err := os.Symlink("../../runtime/plugin.py", link); err != nil {
		t.Fatal(err)
	}
	_, _, reason := seedLiveAgain(t, live)
	if reason != "" || current(t, live) == "" {
		t.Fatalf("a capture with a relative plugin link was not made current: %s", reason)
	}
	if got := readOr(link); got != "module" {
		t.Errorf("the plugin link reads %q, want %q", got, "module")
	}
	if got, err := os.Readlink(link); err != nil || got != filepath.Join(live, "cache/.triton/runtime/plugin.py") {
		t.Errorf("the plugin link names %q (%v), want the absolute path it resolved to", got, err)
	}
	live = filepath.Join(t.TempDir(), "cachedir")
	writeTree(t, live, map[string]string{tc + "/x/k.so": "kernel", tc + "/y/plugin.py": "inside"})
	link = filepath.Join(live, tc, "x", "plugin.py")
	if err := os.Symlink("../y/plugin.py", link); err != nil {
		t.Fatal(err)
	}
	if _, _, reason := seedLiveAgain(t, live); reason != "" {
		t.Fatalf("not seeded: %s", reason)
	}
	if got := readOr(link); got != "inside" {
		t.Errorf("a link inside the caches reads %q", got)
	}
	if got, _ := os.Readlink(link); got != filepath.Join(live, tc, "y/plugin.py") {
		t.Errorf("a link inside the caches names %q, want its consumer path", got)
	}
}

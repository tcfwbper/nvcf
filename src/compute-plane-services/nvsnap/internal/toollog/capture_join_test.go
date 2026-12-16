// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package toollog

import (
	"bytes"
	"testing"
)

// joinMarker stands in for a tool's decisive line (the rollback warning).
const joinMarker = "suspend failed and so did the rollback (pid 4242)"

// filler is n bytes of progress lines.
func filler(n int) []byte {
	line := []byte("pid=1 progress: 0123456789abcdef\n")
	b := bytes.Repeat(line, n/len(line)+1)
	return b[:n]
}

// linesHold reports whether a line Lines gives holds s.
func linesHold(c *Capture, s string) bool {
	found := false
	c.Lines(func(l []byte) { found = found || bytes.Contains(l, []byte(s)) })
	return found
}

// A marker that crosses the head and the end of a capture that dropped
// nothing is one line, at every byte offset across the boundary and
// however the writes fell: Contains and Lines both find it.
func TestCapture_MarkerAcrossTheJoin(t *testing.T) {
	half := MaxBytes / 2
	for k := 0; k <= len(joinMarker); k++ {
		// The marker starts k bytes before the boundary: a newline ends
		// the filler so the marker is a line of its own.
		pre := filler(half - k)
		pre[len(pre)-1] = '\n'
		for _, split := range []string{"one write", "byte writes at the boundary"} {
			c := NewCapture(0)
			switch split {
			case "one write":
				all := append(append(append([]byte{}, pre...), joinMarker...), "\nnext line\n"...)
				_, _ = c.Err().Write(all)
			default:
				_, _ = c.Err().Write(pre)
				for i := 0; i < len(joinMarker); i++ {
					_, _ = c.Out().Write([]byte{joinMarker[i]})
				}
				_, _ = c.Err().Write([]byte("\nnext line\n"))
			}
			if c.Dropped() {
				t.Fatalf("offset %d, %s: dropped bytes of a %d-byte output", k, split, c.Len())
			}
			if !c.Contains([]byte(joinMarker)) {
				t.Errorf("offset %d, %s: Contains missed the marker", k, split)
			}
			if !linesHold(c, joinMarker) {
				t.Errorf("offset %d, %s: Lines missed the marker", k, split)
			}
		}
	}
}

// A capture that dropped its middle says so (Dropped), and does not join
// across the gap: bytes that were never next to each other are not one
// line, nor a match.
func TestCapture_DroppedMiddleIsNotJoined(t *testing.T) {
	half := MaxBytes / 2
	c := NewCapture(0)
	pre := filler(half - 10)
	pre[len(pre)-1] = '\n'
	_, _ = c.Err().Write(pre)
	_, _ = c.Err().Write([]byte(joinMarker[:10])) // the head ends here
	_, _ = c.Err().Write(filler(MaxBytes))        // the middle, dropped
	// The end starts with the marker's rest: the gap is inside it.
	tail := append([]byte(joinMarker[10:]), '\n')
	_, _ = c.Err().Write(tail)
	_, _ = c.Err().Write(filler(half - len(tail)))
	if !c.Dropped() {
		t.Fatal("a capture past MaxBytes did not say it dropped bytes")
	}
	if c.Contains([]byte(joinMarker)) || linesHold(c, joinMarker) {
		t.Error("a marker made of bytes on both sides of the gap was found")
	}
	// What was not dropped is still found.
	if !c.Contains([]byte(joinMarker[10:])) {
		t.Error("the end's bytes were not found")
	}
}

// A short pipe read must not force an extra near-full allocation just
// before each buffer reaches its limit. Count actual capacity changes
// instead of measuring process-wide allocations from concurrent tests.
func TestCaptureGrowthAfterShortReads(t *testing.T) {
	c := NewCapture(0)
	w := c.Err()
	block := make([]byte, 8191)
	allocated := 0
	for _, size := range []int{MaxBytes / 2, MaxBytes} {
		for left := size; left > 0; {
			head, tail := cap(c.head), cap(c.tail.b)
			n, err := w.Write(block[:min(left, len(block))])
			if err != nil || n == 0 {
				t.Fatalf("capture wrote %d bytes: %v", n, err)
			}
			left -= n
			if cap(c.head) != head {
				allocated += cap(c.head)
			}
			if cap(c.tail.b) != tail {
				allocated += cap(c.tail.b)
			}
		}
	}
	// Doubling spends at most twice the combined final capacities
	// (MaxBytes/2 for the head and MaxBytes for the rolling tail).
	if allocated > 3*MaxBytes {
		t.Fatalf("allocated %d bytes for a capture bounded at %d", allocated, MaxBytes)
	}
}

// A common stdout prefix should have one backing buffer. Adding stderr
// and then rolling stdout must never overwrite the mixed log.
func TestCaptureStdoutPrefix(t *testing.T) {
	c := NewCapture(8)
	_, _ = c.Out().Write([]byte("first"))
	if &c.stdout.b[0] != &c.head[0] {
		t.Error("all-stdout prefix was copied into a second buffer")
	}
	_, _ = c.Err().Write([]byte("warning"))
	_, _ = c.Out().Write([]byte("last\n"))
	if got := c.Stdout(); got != "" || !c.Cut() {
		t.Errorf("truncated stdout = %q, cut = %v", got, c.Cut())
	}
	_, _ = c.Out().Write([]byte("another\nend\n"))
	if got := c.Stdout(); got != "end\n" {
		t.Errorf("stdout = %q", got)
	}
	if got := string(c.head); got != "firstwarninglast\nanother\nend\n" {
		t.Errorf("mixed output = %q", got)
	}
	if got, cut := c.ResultTail(); got != "warning" || cut {
		t.Errorf("status tail = %q, cut = %v", got, cut)
	}
}

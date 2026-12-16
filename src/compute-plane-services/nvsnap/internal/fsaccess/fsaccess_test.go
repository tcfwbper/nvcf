// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package fsaccess

import (
	"encoding/binary"
	"os"
	"testing"
)

func aclBytes(es ...ACLEntry) []byte {
	b := binary.LittleEndian.AppendUint32(nil, 2)
	for _, e := range es {
		b = binary.LittleEndian.AppendUint16(b, e.Tag)
		b = binary.LittleEndian.AppendUint16(b, e.Perm)
		b = binary.LittleEndian.AppendUint32(b, e.ID)
	}
	return b
}

func TestParseACL(t *testing.T) {
	want := []ACLEntry{{ACLUserObj, 6, 0xffffffff}, {ACLUser, 0, 42}, {ACLGroupObj, 4, 0xffffffff}, {ACLMask, 4, 0xffffffff}, {ACLOther, 4, 0xffffffff}}
	got, err := ParseACL(aclBytes(want...))
	if err != nil || len(got) != len(want) {
		t.Fatalf("%v %v", got, err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("entry %d: %+v, want %+v", i, got[i], want[i])
		}
	}
	if got, err := ParseACL(nil); got != nil || err != nil {
		t.Errorf("empty: %v %v", got, err)
	}
	for _, bad := range [][]byte{{1, 0, 0, 0}, {2, 0, 0}, append(aclBytes(), 1, 2, 3)} {
		if _, err := ParseACL(bad); err == nil {
			t.Errorf("%v parsed", bad)
		}
	}
}

// May follows the kernel: owner, named user under the mask, the group
// class under the mask (a matched group that lacks the bit denies; other
// is not consulted), then other.
func TestMay(t *testing.T) {
	owner, member, stranger := Principal{UID: 1, Groups: []int{1}}, Principal{UID: 2, Groups: []int{10}}, Principal{UID: 3, Groups: []int{30}}
	named := Principal{UID: 4, Groups: []int{40}}
	plain := func(mode uint32) Entry { return Entry{Type: TypeFile, Mode: mode, UID: 1, GID: 10} }
	acl := func(mode uint32, es ...ACLEntry) Entry { e := plain(mode); e.ACL = es; return e }
	for name, c := range map[string]struct {
		e    Entry
		p    Principal
		want bool
	}{
		"owner reads 0400":                  {plain(0o400), owner, true},
		"owner without u+r":                 {plain(0o044), owner, false},
		"member reads g+r":                  {plain(0o040), member, true},
		"member never falls to other":       {plain(0o004), member, false},
		"stranger reads o+r":                {plain(0o004), stranger, true},
		"privileged reads 0000":             {plain(0), Principal{UID: 9, Privileged: true}, true},
		"named user denied":                 {acl(0o644, ACLEntry{ACLUserObj, 6, 0}, ACLEntry{ACLUser, 0, 4}, ACLEntry{ACLGroupObj, 4, 0}, ACLEntry{ACLMask, 4, 0}, ACLEntry{ACLOther, 4, 0}), named, false},
		"named user masked":                 {acl(0o604, ACLEntry{ACLUserObj, 6, 0}, ACLEntry{ACLUser, 4, 4}, ACLEntry{ACLGroupObj, 0, 0}, ACLEntry{ACLMask, 0, 0}, ACLEntry{ACLOther, 4, 0}), named, false},
		"named group denies its member":     {acl(0o644, ACLEntry{ACLUserObj, 6, 0}, ACLEntry{ACLGroupObj, 4, 0}, ACLEntry{ACLGroup, 0, 30}, ACLEntry{ACLMask, 4, 0}, ACLEntry{ACLOther, 4, 0}), stranger, false},
		"named group grants under the mask": {acl(0o640, ACLEntry{ACLUserObj, 6, 0}, ACLEntry{ACLGroupObj, 0, 0}, ACLEntry{ACLGroup, 4, 30}, ACLEntry{ACLMask, 4, 0}, ACLEntry{ACLOther, 0, 0}), stranger, true},
		"other under an ACL":                {acl(0o644, ACLEntry{ACLUserObj, 6, 0}, ACLEntry{ACLGroupObj, 4, 0}, ACLEntry{ACLMask, 4, 0}, ACLEntry{ACLOther, 4, 0}), named, true},
	} {
		if got := May(c.e, c.p, PermRead); got != c.want {
			t.Errorf("%s: %v, want %v", name, got, c.want)
		}
	}
}

// A file behind a directory the reader cannot search is not readable.
func TestReadableNeedsSearch(t *testing.T) {
	p := Principal{UID: 2, Groups: []int{2}}
	root := Entry{Path: ".", Type: TypeDir, Mode: 0o755, UID: 1, GID: 1}
	private := Entry{Path: "d", Type: TypeDir, Mode: 0o700, UID: 1, GID: 1}
	f := Entry{Path: "d/f", Type: TypeFile, Mode: 0o644, UID: 1, GID: 1}
	if Readable([]Entry{root, private}, f, p) {
		t.Error("read through a private directory")
	}
	if !Readable([]Entry{root}, Entry{Path: "f", Type: TypeFile, Mode: 0o644, UID: 1, GID: 1}, p) {
		t.Error("a plain file was not readable")
	}
	if Searchable([]Entry{root}, private, p) || !Searchable([]Entry{root}, root, p) {
		t.Error("Searchable")
	}
}

// Posture: group and other read only when everyone in the class could
// read the original; never write for others on a file; no special bits;
// directories 0733.
func TestPosture(t *testing.T) {
	root := Entry{Path: ".", Type: TypeDir, Mode: 0o755}
	shut := Entry{Path: ".", Type: TypeDir, Mode: 0o750}
	withACL := Entry{Path: ".", Type: TypeDir, Mode: 0o755, ACL: []ACLEntry{{ACLUserObj, 7, 0}}}
	f := func(mode uint32, gid int) Entry { return Entry{Type: TypeFile, Mode: mode, GID: gid} }
	for name, c := range map[string]struct {
		chain []Entry
		e     Entry
		want  os.FileMode
	}{
		"plain 0644":             {[]Entry{root}, f(0o644, 5), 0o644},
		"group writable 0666":    {[]Entry{root}, f(0o666, 5), 0o644},
		"setuid 04755":           {[]Entry{root}, f(0o4755, 5), 0o744},
		"private 0600":           {[]Entry{root}, f(0o600, 5), 0o600},
		"other group 0640":       {[]Entry{root}, f(0o640, 6), 0o600},
		"group, no owner read":   {[]Entry{root}, f(0o044, 5), 0o400},
		"behind 0750":            {[]Entry{shut}, f(0o644, 5), 0o600},
		"behind an ACL":          {[]Entry{withACL}, f(0o644, 5), 0o600},
		"own ACL":                {[]Entry{root}, Entry{Type: TypeFile, Mode: 0o644, GID: 5, ACL: []ACLEntry{{ACLUserObj, 6, 0}}}, 0o600},
		"directory 0755":         {[]Entry{root}, Entry{Type: TypeDir, Mode: 0o755, GID: 5}, 0o777},
		"directory 0700":         {[]Entry{root}, Entry{Type: TypeDir, Mode: 0o700, GID: 5}, 0o733},
		"sticky directory 01777": {[]Entry{root}, Entry{Type: TypeDir, Mode: 0o1777, GID: 5}, 0o777},
	} {
		if got := Posture(c.chain, c.e, 5); got != c.want {
			t.Errorf("%s: %o, want %o", name, got, c.want)
		}
	}
}

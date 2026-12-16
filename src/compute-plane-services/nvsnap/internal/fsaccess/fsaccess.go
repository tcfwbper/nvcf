// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package fsaccess judges, from recorded metadata, who could read a file
// of a tree, and gives a copy of it a posture that never lets anyone read
// it who could not read the original (docs/design/V2-CACHEDIR-FALLBACK.md,
// invariant I1 of the cold namespace cachedir).
//
// The rule is the kernel's: search on every directory on the way, read on
// the file, each decided by the POSIX ACL algorithm (owner, then a named
// user under the mask, then the group class under the mask, then other)
// or, without an ACL, by the mode bits.
package fsaccess

import (
	"encoding/binary"
	"errors"
	"os"
	"slices"
)

// Entry types.
const (
	TypeDir  = "dir"
	TypeFile = "file"
	TypeLink = "link"
)

// Permission bits of one class.
const (
	PermRead   = 4
	PermWrite  = 2
	PermSearch = 1
)

// POSIX ACL tags (linux/posix_acl_xattr.h).
const (
	ACLUserObj  = 0x01
	ACLUser     = 0x02
	ACLGroupObj = 0x04
	ACLGroup    = 0x08
	ACLMask     = 0x10
	ACLOther    = 0x20
)

// ACLXattr is the access ACL's extended attribute.
const ACLXattr = "system.posix_acl_access"

// ACLEntry is one entry of an access ACL.
type ACLEntry struct {
	Tag  uint16 `json:"tag"`
	Perm uint16 `json:"perm"`
	ID   uint32 `json:"id"`
}

// Entry is one path of a tree, relative to its root ("." for the root),
// with the metadata access is judged from.
type Entry struct {
	Path string     `json:"path"`
	Type string     `json:"type"`
	Mode uint32     `json:"mode"` // permission and special bits
	UID  int        `json:"uid"`
	GID  int        `json:"gid"`
	ACL  []ACLEntry `json:"acl,omitempty"`
	// Size and Sha256 are a file's; Target is a link's.
	Size   int64  `json:"size,omitempty"`
	Sha256 string `json:"sha256,omitempty"`
	Target string `json:"target,omitempty"`
}

// Principal is a reader: its uid, every group it is in, and whether it
// reads past permissions (CAP_DAC_OVERRIDE or CAP_DAC_READ_SEARCH).
type Principal struct {
	UID        int   `json:"uid"`
	Groups     []int `json:"groups,omitempty"`
	Privileged bool  `json:"privileged,omitempty"`
}

// ParseACL decodes an access ACL xattr; nil for an empty one.
func ParseACL(b []byte) ([]ACLEntry, error) {
	if len(b) == 0 {
		return nil, nil
	}
	if len(b) < 4 || binary.LittleEndian.Uint32(b) != 2 || (len(b)-4)%8 != 0 {
		return nil, errors.New("not a version 2 POSIX ACL")
	}
	var out []ACLEntry
	for b = b[4:]; len(b) >= 8; b = b[8:] {
		out = append(out, ACLEntry{binary.LittleEndian.Uint16(b), binary.LittleEndian.Uint16(b[2:]), binary.LittleEndian.Uint32(b[4:])})
	}
	return out, nil
}

// May reports whether p has every bit of want (PermRead, PermSearch) on e.
func May(e Entry, p Principal, want uint16) bool {
	if p.Privileged {
		return true
	}
	mode := uint16(e.Mode & 0o777) //nolint:gosec // masked
	if p.UID == e.UID {
		return mode>>6&want == want
	}
	in := func(g int) bool { return slices.Contains(p.Groups, g) }
	if len(e.ACL) == 0 {
		if in(e.GID) {
			return mode>>3&want == want
		}
		return mode&want == want
	}
	mask, other := uint16(7), uint16(0)
	for _, a := range e.ACL {
		switch a.Tag {
		case ACLMask:
			mask = a.Perm
		case ACLOther:
			other = a.Perm
		}
	}
	for _, a := range e.ACL {
		if a.Tag == ACLUser && int(a.ID) == p.UID {
			return a.Perm&mask&want == want
		}
	}
	matched := false
	for _, a := range e.ACL {
		if (a.Tag == ACLGroupObj && in(e.GID)) || (a.Tag == ACLGroup && in(int(a.ID))) {
			matched = true
			if a.Perm&mask&want == want {
				return true
			}
		}
	}
	if matched {
		return false
	}
	return other&want == want
}

// Readable reports whether p could read e (list it, for a directory),
// reached through chain, the directories from the root down to e's
// parent: search on each, read on e.
func Readable(chain []Entry, e Entry, p Principal) bool {
	for _, d := range chain {
		if d.Type != TypeDir || !May(d, p, PermSearch) {
			return false
		}
	}
	return May(e, p, PermRead)
}

// Searchable reports whether p could reach into directory e through
// chain: search on each directory of chain and on e.
func Searchable(chain []Entry, e Entry, p Principal) bool {
	for _, d := range append(chain[:len(chain):len(chain)], e) {
		if d.Type != TypeDir || !May(d, p, PermSearch) {
			return false
		}
	}
	return true
}

// open reports a path that every principal reaches the same way: no ACL
// on it or on a directory on the way, and search in all three classes of
// every directory on the way.
func open(chain []Entry, e Entry) bool {
	if len(e.ACL) != 0 {
		return false
	}
	for _, d := range chain {
		if len(d.ACL) != 0 || d.Mode&0o111 != 0o111 {
			return false
		}
	}
	return true
}

// GroupMayRead reports whether every member of group g could read e
// through chain, whichever class each member fell into there: as e's
// owner (u+r), in its group (g+r, e's group being g), with no ACL to
// say otherwise and every directory on the way searchable by all.
func GroupMayRead(chain []Entry, e Entry, g int) bool {
	return open(chain, e) && e.GID == g && e.Mode&0o440 == 0o440
}

// AllMayRead reports whether every principal could read e through chain.
func AllMayRead(chain []Entry, e Entry) bool {
	return open(chain, e) && e.Mode&0o444 == 0o444
}

// Posture is the mode of the copy of e, owned by the target and group g,
// reached through directories of this same posture (each searchable by
// all): no one but the target reads it unless everyone in that class
// could read e; nobody but the target writes a file; no special bits.
//
// A file keeps its owner's bits plus read (the target is given only files
// it could read). A directory is 0733: every user of the pod may create
// and replace entries (v1's directory posture), listing only as above.
func Posture(chain []Entry, e Entry, g int) os.FileMode {
	var m uint32
	switch e.Type {
	case TypeDir:
		m = 0o733
	default:
		m = (e.Mode & 0o700) | 0o400
	}
	if GroupMayRead(chain, e, g) {
		m |= 0o040
	}
	if AllMayRead(chain, e) {
		m |= 0o004
	}
	return os.FileMode(m)
}

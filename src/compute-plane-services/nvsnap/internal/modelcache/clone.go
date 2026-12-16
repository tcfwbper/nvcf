// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelcache

import (
	"crypto/sha256"
	"errors"
	"io"
	"os"

	"golang.org/x/sys/unix"
)

// A seed copies a local generation into the pod's volume. The cache root
// and the volume are on one filesystem when the root is on the kubelet's
// disk (docs/design/node-model-cache.md, "Sizing"). There copy_file_range
// lets the kernel clone the file's extents where the filesystem supports
// it (XFS with reflink, btrfs): no byte of the model is copied, and the
// clone is copy-on-write, so the workload writing its file never changes
// the cache's. Elsewhere (ext4) the kernel copies, without passing the
// bytes through the helper. Either way the file the pod gets is then read
// and checked against its manifest entry, so a tree that fails
// verification is never served.

// copyRange is copy_file_range; a test replaces it.
var copyRange = unix.CopyFileRange

// closeFile closes a seeded file; a test replaces it.
var closeFile = (*os.File).Close

// cloneChecked writes src to the new file out, by copy_file_range when the
// kernel offers it and a plain copy otherwise, and checks out holds e's
// size and sha256. An error closing out (a write the filesystem reports
// only then, as NFS can) fails the copy, as for the plain copy.
func cloneChecked(src *os.File, out string, e Entry) (err error) {
	f, err := os.OpenFile(out, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	defer func() {
		if cerr := closeFile(f); err == nil {
			err = cerr
		}
	}()
	n, err := copyRanges(src, f, e.Size+1)
	if err != nil {
		return err
	}
	if n != e.Size {
		return ErrCorrupt
	}
	h := sha256.New()
	if _, err := io.Copy(h, io.NewSectionReader(f, 0, e.Size)); err != nil {
		return err
	}
	if !sumIs(h, e.SHA256) {
		return ErrCorrupt
	}
	return nil
}

// copyRanges copies at most max bytes from the start of src to dst and
// returns how many. It falls back to a plain copy, from where it is, when
// copy_file_range is not available between the two files.
func copyRanges(src, dst *os.File, max int64) (int64, error) {
	var off int64
	for off < max {
		inOff, outOff := off, off
		chunk := max - off
		if chunk > 1<<30 {
			chunk = 1 << 30
		}
		n, err := copyRange(int(src.Fd()), &inOff, int(dst.Fd()), &outOff, int(chunk), 0)
		if err != nil {
			if errors.Is(err, unix.EINTR) {
				continue
			}
			if errors.Is(err, unix.EXDEV) || errors.Is(err, unix.ENOSYS) || errors.Is(err, unix.EOPNOTSUPP) ||
				errors.Is(err, unix.EINVAL) || errors.Is(err, unix.EBADF) {
				m, cerr := io.Copy(io.NewOffsetWriter(dst, off), io.NewSectionReader(src, off, max-off))
				return off + m, cerr
			}
			return off, err
		}
		if n == 0 {
			break
		}
		off += int64(n)
	}
	return off, nil
}

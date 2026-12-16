// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelcache

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// A key whose copy is in view already has its family recorded: otherwise,
// for a moment, the copy is no sibling of anything, and a link decided
// then sees one sibling fewer (two siblings that disagree look like one).
// Harvest, Fetch and Link each record Limits.Family before the rename.
func TestPublishRecordsTheFamilyBeforeTheCopyIsInView(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	family := Family("namespace:ns", "ngc://org/team/model:1")
	seen := map[string]string{}
	afterPublish = func(gen string) {
		key := filepath.Base(filepath.Dir(gen))
		seen[key] = s.FamilyOf(key)
	}
	defer func() { afterPublish = nil }()

	src := modelTree(t)
	hgen, err := s.Harvest("kharvest", src, Limits{Family: family})
	must(t, err)
	m, err := ReadManifest(hgen)
	must(t, err)
	open := func(rel string) (ReadCloser, error) {
		return os.Open(filepath.Join(hgen, TreeDir, filepath.FromSlash(rel)))
	}
	_, err = s.Fetch("kfetch", m, open, Limits{Family: family})
	must(t, err)
	_, err = s.Link("klink", hgen, m, Limits{Family: family})
	must(t, err)
	for _, key := range []string{"kharvest", "kfetch", "klink"} {
		if seen[key] != family {
			t.Errorf("%s: family when its copy came into view %q, want %q", key, seen[key], family)
		}
	}
}

// Writers of a key's family that run at once (a publish and the agent's
// SetFamily, or two publishes) each write their own temporary file: none
// renames away another's, and none fails.
func TestConcurrentFamilyWritersDoNotCollide(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	family := Family("namespace:ns", "ngc://org/team/model:1")
	src := modelTree(t)
	var wg sync.WaitGroup
	errs := make(chan error, 400)
	for w := 0; w < 8; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < 40; i++ {
				if w == 0 && i%10 == 0 {
					if _, err := s.Harvest("kconc", src, Limits{Family: family}); err != nil {
						errs <- fmt.Errorf("publish: %w", err)
					}
					continue
				}
				if err := s.SetFamily("kconc", family); err != nil {
					errs <- fmt.Errorf("set family: %w", err)
				}
			}
		}(w)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	if got := s.FamilyOf("kconc"); got != family {
		t.Fatalf("family %q, want %q", got, family)
	}
	ents, err := os.ReadDir(s.KeyDir("kconc"))
	must(t, err)
	for _, e := range ents {
		if strings.Contains(e.Name(), "tmp") {
			t.Errorf("a temporary file is left: %s", e.Name())
		}
	}
}

// A temporary key file a writer left (the agent stopped between its
// write and its rename) is removed when the agent starts.
func TestCleanAttemptsRemovesLeftTemporaryKeyFiles(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	must(t, s.SetFamily("kleft", Family("namespace:ns", "ngc://org/team/model:1")))
	left := filepath.Join(s.KeyDir("kleft"), keyTmpPrefix+familyFile+"-123")
	must(t, os.WriteFile(left, []byte("x"), 0o644))
	must(t, s.CleanAttempts())
	if _, err := os.Stat(left); !os.IsNotExist(err) {
		t.Fatalf("the left temporary file is still there: %v", err)
	}
	if s.FamilyOf("kleft") == "" {
		t.Fatal("the family record went too")
	}
}

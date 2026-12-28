package warp

import (
	"context"
	"fmt"
	"hash/fnv"
	"testing"
)

func affinityTestPool(n int) *Pool {
	p := &Pool{ctx: context.Background(), size: n, changed: make(chan struct{})}
	for i := 0; i < n; i++ {
		p.active = append(p.active, &exit{id: fmt.Sprintf("exit-%d", i)})
	}
	return p
}

func acquireID(t *testing.T, p *Pool, affinity string) string {
	t.Helper()
	lease, err := p.AcquireAffinity(context.Background(), affinity)
	if err != nil {
		t.Fatalf("AcquireAffinity(%q): %v", affinity, err)
	}
	defer lease.Release()
	return lease.exit.id
}

func TestAcquireAffinitySticksToOneExit(t *testing.T) {
	p := affinityTestPool(4)
	first := acquireID(t, p, "ses_abc")
	for i := 0; i < 8; i++ {
		if got := acquireID(t, p, "ses_abc"); got != first {
			t.Fatalf("acquire %d = %q, want sticky %q", i, got, first)
		}
	}
}

func TestAcquireAffinitySpreadsSessions(t *testing.T) {
	p := affinityTestPool(4)
	seen := map[string]bool{}
	for i := 0; i < 40; i++ {
		seen[acquireID(t, p, fmt.Sprintf("ses_%d", i))] = true
	}
	if len(seen) < 3 {
		t.Fatalf("40 sessions landed on %d exits, want spread across the pool", len(seen))
	}
}

func TestAcquireEmptyAffinityRoundRobins(t *testing.T) {
	p := affinityTestPool(3)
	want := []string{"exit-0", "exit-1", "exit-2", "exit-0"}
	for i, w := range want {
		if got := acquireID(t, p, ""); got != w {
			t.Fatalf("acquire %d = %q, want round-robin %q", i, got, w)
		}
	}
}

func TestAcquireAffinitySkipsRetiredStartExit(t *testing.T) {
	p := affinityTestPool(4)
	hash := fnv.New64a()
	_, _ = hash.Write([]byte("ses_abc"))
	start := int(hash.Sum64() % uint64(len(p.active)))
	p.active[start].retired = true
	want := p.active[(start+1)%len(p.active)].id
	if got := acquireID(t, p, "ses_abc"); got != want {
		t.Fatalf("acquire = %q, want next exit %q after retired start", got, want)
	}
}

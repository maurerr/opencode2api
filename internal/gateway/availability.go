package gateway

import (
	"context"
	"errors"
	"strings"

	"time"

	"opencode2api/internal/config"
	"opencode2api/internal/models"
)

// AvailabilitySnapshot returns the availability state of every free model in
// the current runtime's catalog.
func (m *RuntimeController) AvailabilitySnapshot() []models.Availability {
	items := []models.Availability{}
	hiddenItems := []models.Availability{}
	r := m.current.Load()
	if r == nil {
		return items
	}
	for _, model := range r.gateway.catalog.ListAll() {
		hidden := r.gateway.catalog.IsHidden(model)
		// The page probes free models, but it is also the only place to unhide
		// a model, so hidden ones are listed even when they are not free.
		if !hidden && !r.gateway.catalog.IsFreeModel(model) {
			continue
		}
		item := r.availability.Get(model)
		item.Hidden = hidden
		// Hidden models are not probed and cannot be routed to, but this page is
		// the only place to unhide them, so they stay listed at the tail.
		if hidden {
			hiddenItems = append(hiddenItems, item)
			continue
		}
		items = append(items, item)
	}
	return append(items, hiddenItems...)
}

// RestoreModel re-enables a free model by putting it under manual control
// (see AvailabilityRegistry.Restore), which also discards the results of
// probes already in flight. It fails for a model that is not a free model of
// the current catalog.
func (m *RuntimeController) RestoreModel(model string) error {
	m.updateMu.Lock()
	defer m.updateMu.Unlock()
	r := m.current.Load()
	if r == nil {
		return errors.New("gateway runtime is unavailable")
	}
	for _, item := range m.AvailabilitySnapshot() {
		if item.Model == model {
			return r.availability.Restore(model, time.Now().UTC())
		}
	}
	return errors.New("unknown free model")
}

// SetManualModel switches a free model between manual and automatic control.
// Manual models stay enabled and are excluded from automatic probing.
func (m *RuntimeController) SetManualModel(model string, manual bool) error {
	m.updateMu.Lock()
	defer m.updateMu.Unlock()
	r := m.current.Load()
	if r == nil {
		return errors.New("gateway runtime is unavailable")
	}
	for _, item := range m.AvailabilitySnapshot() {
		if item.Model == model {
			return r.availability.SetManual(model, manual, time.Now().UTC())
		}
	}
	return errors.New("unknown free model")
}

// SetHiddenModel adds or removes a model from the operator blocklist. The model
// does not have to exist yet: pre-hiding an upcoming model is allowed, which is
// why the ID is not validated against the catalog. Update() re-reads the live
// configuration and persists the change, so a console save racing this call
// cannot drop the edit.
func (m *RuntimeController) SetHiddenModel(model string, hidden bool) error {
	model = strings.TrimSpace(model)
	if model == "" {
		return errors.New("model is required")
	}
	_, err := m.Update(func(candidate *config.Config) error {
		next := make([]string, 0, len(candidate.Models.Hidden)+1)
		found := false
		for _, item := range candidate.Models.Hidden {
			if item == model {
				found = true
				if !hidden {
					continue
				}
			}
			next = append(next, item)
		}
		if hidden && !found {
			next = append(next, model)
		}
		candidate.Models.Hidden = next
		return nil
	})
	return err
}

// startAvailabilityChecks probes due free models at once and then every
// minute until Shutdown or the root context stops it. It runs on the
// controller's root context, so it survives runtime swaps.
func (m *RuntimeController) startAvailabilityChecks() {
	ctx, cancel := context.WithCancel(m.root)
	m.availabilityCancel = cancel
	m.availabilitySweep = make(chan struct{}, 1)
	go func() {
		ticker := time.NewTicker(time.Minute)
		defer ticker.Stop()
		for {
			m.checkFreeModels(ctx)
			select {
			case <-ctx.Done():
				return
			case <-m.availabilitySweep:
			case <-ticker.C:
			}
		}
	}()
}

// RequestAvailabilitySweep marks every automatic free model due for a probe
// and wakes the probe loop, so the availability page's refresh re-probes
// instead of waiting out the minute ticker. A request while a sweep is
// already queued is a no-op: the queued sweep reads the freshly marked
// records as it iterates.
func (m *RuntimeController) RequestAvailabilitySweep() {
	r := m.current.Load()
	if r == nil {
		return
	}
	if err := r.availability.ScheduleSweep(); err != nil {
		m.logger.Warn("model availability sweep could not be scheduled", "error", err)
	}
	select {
	case m.availabilitySweep <- struct{}{}:
	default:
	}
}

// checkFreeModels probes, one at a time, every free model under automatic
// control whose next check is due. A result is recorded only while the
// runtime that ran the probe is still current.
// When models.active_probes is false, automatic synthetic inference probes are skipped
// to eliminate quota waste, relying entirely on passive telemetry from live requests.
func (m *RuntimeController) checkFreeModels(ctx context.Context) {
	r := m.current.Load()
	if r == nil || !r.gateway.cfg.Models.ActiveProbes {
		return
	}
	for _, item := range m.AvailabilitySnapshot() {
		if ctx.Err() != nil {
			return
		}
		// The operator blocklist is a true blocklist: a hidden model is not
		// exposed, not routed, and not probed. Skipping it here keeps a model
		// nobody can call from generating upstream traffic every minute.
		if item.Hidden {
			continue
		}
		r := m.current.Load()
		if r == nil {
			return
		}
		// A WARP probe is a real OpenCode request: an automatic sweep must not
		// take the last exit and rotate it away on a 429. Wait until the pool
		// has a spare, and stop the sweep entirely once one probe has retired
		// an exit, so a burst of probes cannot drain the warm bench.
		var warpCooling int
		if r.gateway.warp != nil {
			snapshot := r.gateway.warp.Snapshot()
			if snapshot.Active <= 1 {
				return
			}
			warpCooling = snapshot.Cooling
		}
		item = r.availability.Get(item.Model)
		if item.Manual {
			continue
		}
		if time.Now().Before(item.NextCheck) {
			continue
		}
		result := r.gateway.probeFreeModel(ctx, item.Model)
		if !result.attempted || ctx.Err() != nil {
			continue
		}
		// Config changes may replace credentials or endpoints during a probe.
		m.updateMu.Lock()
		if m.current.Load() == r {
			if err := r.availability.Record(item.Model, item.Generation, result.success, result.reason, result.channel, time.Now().UTC(), result.effort); err != nil {
				m.logger.Warn("model availability state save failed", "error", err)
			}
			m.logger.Info("free model availability checked", "component", "models", "event", "availability_checked", "model", item.Model, "available", result.success, "reason", result.reason, "channel", result.channel, "proxy", result.proxy)
		}
		m.updateMu.Unlock()
		if r.gateway.warp != nil && r.gateway.warp.Snapshot().Cooling > warpCooling {
			// The probe's 429 retired an exit. Leave the rest of the sweep for
			// the next tick instead of spending the remaining warm exits.
			return
		}
	}
}

// ProbeResult is the JSON view of a manual one-off free-model probe.
type ProbeResult struct {
	Model     string `json:"model"`
	Attempted bool   `json:"attempted"`
	Success   bool   `json:"success"`
	Reason    string `json:"reason"`
	Channel   string `json:"channel"`
	Proxy     string `json:"proxy,omitempty"`
	Recorded  bool   `json:"recorded"`
}

// ProbeNow runs a one-off probe for a model without waiting for the minutely
// scheduler. Manual models are probed
// for display but their result is never recorded (manual records are frozen
// by design). The caller blocks up to ~80s.
func (m *RuntimeController) ProbeNow(model string) (ProbeResult, error) {
	model = strings.TrimSpace(model)
	if model == "" {
		return ProbeResult{}, errors.New("model is required")
	}
	r := m.current.Load()
	if r == nil {
		return ProbeResult{}, errors.New("gateway runtime is unavailable")
	}
	item := r.availability.Get(model)
	ctx, cancel := context.WithTimeout(m.root, 80*time.Second)
	defer cancel()
	result := r.gateway.probeFreeModel(ctx, model)
	out := ProbeResult{
		Model: model, Attempted: result.attempted,
		Success: result.success, Reason: result.reason, Channel: result.channel,
		Proxy: result.proxy,
	}
	if !result.attempted {
		return out, nil
	}
	m.updateMu.Lock()
	defer m.updateMu.Unlock()
	if m.current.Load() != r {
		return out, nil
	}
	// Re-read: a concurrent save may have switched the model to manual.
	item = r.availability.Get(model)
	if item.Manual || r.gateway.catalog.IsHidden(model) {
		return out, nil
	}
	if err := r.availability.Record(model, item.Generation, result.success, result.reason, result.channel, time.Now().UTC(), result.effort); err != nil {
		return out, err
	}
	out.Recorded = true
	m.logger.Info("manual model probe finished", "component", "models", "event", "manual_probe", "model", model, "available", result.success, "reason", result.reason, "channel", result.channel, "proxy", result.proxy)
	return out, nil
}

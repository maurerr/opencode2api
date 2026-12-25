package admin

import (
	"net/http"
	"opencode2api/internal/httpx"
)

// handleAvailability lists the free models with their probe state, so the
// availability page can show which ones are disabled and why.
func (a *Server) handleAvailability(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"models": a.manager.AvailabilitySnapshot()})
}

// handleProbeModels marks every automatic free model due and wakes the probe
// loop, so the availability page's refresh triggers a real re-probe instead
// of only reloading the cached snapshot. It answers with the current
// availability list; the fresh results land as the sweep records them.
func (a *Server) handleProbeModels(w http.ResponseWriter, r *http.Request) {
	a.manager.RequestAvailabilitySweep()
	a.handleAvailability(w, r)
}

// handleRestoreModel returns a disabled free model to manual control, which
// re-enables it and keeps automatic probes from disabling it again. It answers
// with the refreshed availability list.
func (a *Server) handleRestoreModel(w http.ResponseWriter, r *http.Request) {
	var input struct {
		Model string `json:"model"`
	}
	if err := decodeAdminJSON(w, r, &input); err != nil {
		writeAdminError(w, 400, "invalid_request", err.Error())
		return
	}
	if err := a.manager.RestoreModel(input.Model); err != nil {
		writeAdminError(w, 400, "restore_failed", a.manager.Redact(err.Error()))
		return
	}
	a.handleAvailability(w, r)
}

// handleManualModel switches a free model between manual and automatic
// control: a manual model stays enabled and is not probed, while switching
// back to automatic schedules a probe. It answers with the refreshed list.
func (a *Server) handleManualModel(w http.ResponseWriter, r *http.Request) {
	var input struct {
		Model  string `json:"model"`
		Manual *bool  `json:"manual"`
	}
	if err := decodeAdminJSON(w, r, &input); err != nil {
		writeAdminError(w, 400, "invalid_request", err.Error())
		return
	}
	if input.Manual == nil {
		writeAdminError(w, 400, "invalid_request", "manual is required")
		return
	}
	if err := a.manager.SetManualModel(input.Model, *input.Manual); err != nil {
		writeAdminError(w, 400, "manual_failed", a.manager.Redact(err.Error()))
		return
	}
	a.handleAvailability(w, r)
}

func (a *Server) handleHideModel(w http.ResponseWriter, r *http.Request) {
	var input struct {
		Model  string `json:"model"`
		Hidden *bool  `json:"hidden"`
	}
	if err := decodeAdminJSON(w, r, &input); err != nil {
		writeAdminError(w, 400, "invalid_request", err.Error())
		return
	}
	if input.Hidden == nil {
		writeAdminError(w, 400, "invalid_request", "hidden is required")
		return
	}
	if err := a.manager.SetHiddenModel(input.Model, *input.Hidden); err != nil {
		writeAdminError(w, 400, "hide_failed", a.manager.Redact(err.Error()))
		return
	}
	a.handleAvailability(w, r)
}

// handleProbeModel runs a one-off probe for a single model now, instead of
// waiting for the availability sweep. It answers with the probe result.
func (a *Server) handleProbeModel(w http.ResponseWriter, r *http.Request) {
	var input struct {
		Model string `json:"model"`
	}
	if err := decodeAdminJSON(w, r, &input); err != nil {
		writeAdminError(w, 400, "invalid_request", err.Error())
		return
	}
	result, err := a.manager.ProbeNow(input.Model)
	if err != nil {
		writeAdminError(w, 400, "probe_failed", a.manager.Redact(err.Error()))
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"probe": result})
}

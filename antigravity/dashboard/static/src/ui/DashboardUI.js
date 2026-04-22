/**
 * ui/DashboardUI.js
 * Controls all HUD DOM elements: dials, telemetry bars, ADAS radar,
 * event log, connection badge, and alert banner.
 */

export class DashboardUI {
    constructor() {
        // Cache all DOM elements defensively
        this._els = {};
        const ids = [
            'val-speed', 'speed-arc', 'val-gear',
            'val-target', 'target-arc', 'val-rule',
            'bar-throttle', 'bar-brake', 'bar-steer',
            'alert-banner',
            'ts-left', 'ts-right',
            'radar-lead', 'radar-dist',
            'speed-sign', 'ped-warn',
            'adas-radar',
            'chip-acc', 'chip-lka', 'chip-tja', 'chip-emb',
            'tick-val', 'sim-state-val', 'obj-count-val',
            'stat-x', 'stat-y', 'stat-yaw', 'stat-decision',
            'conn-badge', 'conn-text',
            'event-log',
            'start-overlay', 'offline-overlay', 'reconnect-countdown',
            'btn-start-engine', 'gear-row',
        ];
        ids.forEach(id => {
            this._els[id] = document.getElementById(id);
        });

        // Dial arc constants — 270° arc at r=85: circumference fraction = 537px
        this._ARC_FULL = 537;

        // Event log ring buffer
        this._logEntries = [];
        this._lastDecisionState = null;
    }

    // ─── MAIN UPDATE ──────────────────────────────────────────────────────────

    update(state) {
        try {
            if (!state || !state.ego || !state.decision) return;
            this._updateDials(state);
            this._updateTelemetryBars(state);
            this._updateADAS(state);
            this._updateChips(state);
            this._updateTicker(state);
            this._updateEventLog(state);
        } catch (e) {
            console.warn('[DashboardUI] Update error:', e);
        }
    }

    // ─── DIALS ────────────────────────────────────────────────────────────────

    _updateDials(state) {
        const ego = state.ego;
        const decision = state.decision;
        const speedKmh = Math.abs(ego.speed * 3.6);
        const targetKmh = Math.abs(decision.target_speed * 3.6);

        // Speed dial
        this._setEl('val-speed', Math.round(speedKmh));
        const speedOff = this._ARC_FULL - (this._ARC_FULL * Math.min(speedKmh / 160, 1.0) * 0.75);
        this._setStyle('speed-arc', 'strokeDashoffset', speedOff);

        if (ego.brake > 0.08) {
            this._setStyle('speed-arc', 'stroke', '#ff3355');
            this._setStyle('speed-arc', 'filter', 'drop-shadow(0 0 6px rgba(255,51,85,0.6))');
            this._setEl('val-gear', 'BRAKING');
            this._setStyle('val-gear', 'color', 'var(--red, #ff3355)');
        } else if (ego.throttle > 0.05) {
            this._setStyle('speed-arc', 'stroke', '#f0f4ff');
            this._setStyle('speed-arc', 'filter', 'drop-shadow(0 0 6px rgba(240,244,255,0.4))');
            this._setEl('val-gear', 'DRIVING');
            this._setStyle('val-gear', 'color', 'var(--text-2, #8899bb)');
        } else {
            this._setStyle('speed-arc', 'stroke', '#445577');
            this._setStyle('speed-arc', 'filter', 'none');
            this._setEl('val-gear', 'COASTING');
            this._setStyle('val-gear', 'color', 'var(--text-3, #445577)');
        }

        // Target dial  
        this._setEl('val-target', Math.round(targetKmh));
        const targetOff = this._ARC_FULL - (this._ARC_FULL * Math.min(targetKmh / 160, 1.0) * 0.75);
        this._setStyle('target-arc', 'strokeDashoffset', targetOff);

        const rule = decision.rule || 'STANDBY';
        this._setEl('val-rule', rule.toUpperCase().replace(/_/g, ' '));
    }

    // ─── TELEMETRY BARS ───────────────────────────────────────────────────────

    _updateTelemetryBars(state) {
        const ego = state.ego;
        this._setBar('bar-throttle', ego.throttle || 0);
        this._setBar('bar-brake', ego.brake || 0);
        this._setBar('bar-steer', Math.abs(ego.steer || 0));
    }

    _setBar(id, pct) {
        const el = this._els[id];
        if (el) el.style.width = `${Math.min(pct * 100, 100)}%`;
    }

    // ─── ADAS CENTER PANEL ────────────────────────────────────────────────────

    _updateADAS(state) {
        const ego = state.ego;
        const decision = state.decision;

        // Alert banner
        const banner = this._els['alert-banner'];
        if (banner) {
            const reason = (decision.reason || 'SYSTEM ACTIVE').toUpperCase();
            banner.textContent = reason;
            banner.className = 'alert-banner show';
            if (decision.state === 'EMERGENCY_BRAKE' || decision.state === 'STOP') {
                banner.classList.add('danger');
            } else if (decision.state === 'TRAFFIC_JAM' || ego.brake > 0.05) {
                banner.classList.add('warning');
            } else {
                banner.classList.add('info');
            }
        }

        // Speed limit sign
        this._setEl('speed-sign', Math.round((decision.speed_limit || 13.89) * 3.6));

        // Pedestrian warning
        const pedWarn = this._els['ped-warn'];
        if (pedWarn) {
            const showPed = (decision.state || '').includes('PEDESTRIAN');
            pedWarn.style.opacity = showPed ? '1' : '0';
        }

        // Turn signals
        this._updateTurnSignals(decision.state);

        // Lead vehicle radar
        this._updateRadarLead(decision, ego);
    }

    _updateTurnSignals(decisionState) {
        const tsL = this._els['ts-left'];
        const tsR = this._els['ts-right'];
        if (!tsL || !tsR) return;

        if (decisionState === 'LANE_CHANGE_LEFT') {
            tsL.classList.add('blink'); tsR.classList.remove('blink');
        } else if (decisionState === 'LANE_CHANGE_RIGHT') {
            tsR.classList.add('blink'); tsL.classList.remove('blink');
        } else {
            tsL.classList.remove('blink'); tsR.classList.remove('blink');
        }
    }

    _updateRadarLead(decision, ego) {
        const lead = this._els['radar-lead'];
        const dist = this._els['radar-dist'];

        if (!lead || !dist) return;

        if (decision.lead_distance != null) {
            lead.style.opacity = '1';
            dist.style.display = 'block';
            dist.textContent = `${decision.lead_distance.toFixed(1)} m`;

            // Map distance (0–100m) to px bottom (20–160px on radar)
            const pxBottom = 20 + Math.min(decision.lead_distance * 1.4, 150);
            lead.style.bottom = `${pxBottom}px`;
            dist.style.bottom = `${pxBottom + 52}px`;

            // Lateral offset matching ego lateral position
            const lateralPx = -ego.y * 12;
            lead.style.left = `calc(50% + ${lateralPx}px)`;
        } else {
            lead.style.opacity = '0';
            dist.style.display = 'none';
        }
    }

    // ─── ADAS STATE CHIPS ─────────────────────────────────────────────────────

    _updateChips(state) {
        const s = state.decision.state || '';
        this._setChip('chip-acc',  ['LANE_FOLLOW', 'FOLLOW_LEADER'].includes(s), 'info');
        this._setChip('chip-lka',  ['LANE_CHANGE_LEFT', 'LANE_CHANGE_RIGHT', 'LANE_FOLLOW'].includes(s), 'info');
        this._setChip('chip-tja',  s === 'TRAFFIC_JAM', 'warn');
        this._setChip('chip-emb',  s === 'EMERGENCY_BRAKE', 'danger');
    }

    _setChip(id, active, type) {
        const el = this._els[id];
        if (!el) return;
        el.className = 'adas-chip';
        if (active) { el.classList.add('active'); if (type) el.classList.add(type); }
    }

    // ─── INFO TICKER ─────────────────────────────────────────────────────────

    _updateTicker(state) {
        this._setEl('tick-val', state.tick || '--');
        this._setEl('sim-state-val', state.sim_state || '--');
        this._setEl('obj-count-val', state.objects ? state.objects.length : '--');

        const ego = state.ego;
        if (ego) {
            this._setEl('stat-x', ego.x ? ego.x.toFixed(1) : '--');
            this._setEl('stat-y', ego.y ? ego.y.toFixed(1) : '--');
            const yawDeg = ego.yaw ? (ego.yaw * 180 / Math.PI).toFixed(1) : '--';
            this._setEl('stat-yaw', yawDeg + '°');
            this._setEl('stat-decision', (state.decision.state || '--').replace(/_/g, ' '));
        }
    }

    // ─── EVENT LOG ────────────────────────────────────────────────────────────

    _updateEventLog(state) {
        const ds = state.decision.state;
        if (ds === this._lastDecisionState) return; // Only log changes

        this._lastDecisionState = ds;
        const now = new Date();
        const ts = now.toTimeString().slice(0, 8);
        const msg = (ds || 'UNKNOWN').replace(/_/g, ' ');

        let type = 'info';
        if (ds === 'EMERGENCY_BRAKE') type = 'error';
        else if (ds === 'TRAFFIC_JAM' || ds === 'STOP') type = 'warn';

        this._logEntries.unshift({ ts, msg, type });
        if (this._logEntries.length > 20) this._logEntries.pop();

        const log = this._els['event-log'];
        if (!log) return;

        log.innerHTML = this._logEntries.slice(0, 10).map(e =>
            `<div class="log-entry ${e.type}">
                <span class="ts">${e.ts}</span>
                <span class="msg">${e.msg}</span>
            </div>`
        ).join('');
    }

    // ─── CONNECTION STATUS ────────────────────────────────────────────────────

    setConnected() {
        const badge = this._els['conn-badge'];
        const text = this._els['conn-text'];
        if (badge) badge.className = 'conn-badge connected';
        if (text) text.textContent = 'VEHICLE LIVE';

        // Hide offline overlay
        const offline = this._els['offline-overlay'];
        if (offline) offline.classList.remove('show');

        // Enable engine button
        const btn = this._els['btn-start-engine'];
        if (btn) {
            btn.disabled = false;
            btn.textContent = '⏻    Start Engine';
        }
    }

    setDisconnected() {
        const badge = this._els['conn-badge'];
        const text = this._els['conn-text'];
        if (badge) badge.className = 'conn-badge disconnected';
        if (text) text.textContent = 'OFFLINE';

        // dim engine button
        const btn = this._els['btn-start-engine'];
        if (btn) btn.disabled = true;
    }

    setReconnecting(countdownSec) {
        const badge = this._els['conn-badge'];
        const text = this._els['conn-text'];
        if (badge) badge.className = 'conn-badge connecting';
        if (text) text.textContent = 'RECONNECTING';

        const offline = this._els['offline-overlay'];
        if (offline) offline.classList.add('show');

        const cd = this._els['reconnect-countdown'];
        if (cd) cd.textContent = `Attempting in ${countdownSec}s...`;
    }

    // ─── OVERLAY CONTROLS ────────────────────────────────────────────────────

    showGearSelector() {
        const btn = this._els['btn-start-engine'];
        if (btn) btn.style.display = 'none';
        const gearRow = this._els['gear-row'];
        if (gearRow) gearRow.style.display = 'flex';
    }

    hideStartOverlay() {
        const o = this._els['start-overlay'];
        if (o) o.classList.add('hidden');
    }

    showStartOverlay() {
        const o = this._els['start-overlay'];
        if (o) o.classList.remove('hidden');
        const btn = this._els['btn-start-engine'];
        if (btn) btn.style.display = 'block';
        const gearRow = this._els['gear-row'];
        if (gearRow) gearRow.style.display = 'none';
    }

    // ─── HELPERS ─────────────────────────────────────────────────────────────

    _setEl(id, value) {
        const el = this._els[id];
        if (el) el.textContent = value;
    }

    _setStyle(id, prop, value) {
        const el = this._els[id];
        if (el) el.style[prop] = value;
    }
}

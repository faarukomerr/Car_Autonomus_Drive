/**
 * ai/WebSocketManager.js
 * Manages the 20Hz WebSocket link to the Python ADAS backend.
 * Features: exponential backoff reconnection, UI badge callbacks.
 */

export class WebSocketManager {
    constructor(url, interpolator) {
        this.url = url;
        this.interpolator = interpolator;
        this.ws = null;

        // Callbacks — set by consumer
        this.onConnect = null;
        this.onDisconnect = null;
        this.onReconnecting = null; // (secondsUntilRetry) => {}

        // Reconnection state
        this._retryDelay = 2000;  // Start at 2s
        this._maxDelay = 16000;   // Cap at 16s
        this._retryTimer = null;
        this._countdown = null;
        this._alive = true;
    }

    connect() {
        if (!this._alive) return;

        try {
            this.ws = new WebSocket(this.url);

            this.ws.onopen = () => {
                console.log('[WS] Connected to AI Backend');
                this._retryDelay = 2000; // Reset backoff
                if (this.onConnect) this.onConnect();
            };

            this.ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    this.interpolator.updateServerState(data);
                } catch (e) {
                    console.warn('[WS] Parse error:', e);
                }
            };

            this.ws.onerror = () => {
                // Let onclose do the reconnect
            };

            this.ws.onclose = () => {
                console.log('[WS] Disconnected — retrying in', this._retryDelay, 'ms');
                if (this.onDisconnect) this.onDisconnect();
                this._scheduleReconnect();
            };

        } catch (e) {
            console.error('[WS] Could not open WebSocket:', e);
            this._scheduleReconnect();
        }
    }

    _scheduleReconnect() {
        if (!this._alive) return;

        const delaySec = Math.round(this._retryDelay / 1000);

        if (this.onReconnecting) this.onReconnecting(delaySec);

        // Countdown display
        let remaining = delaySec;
        this._countdown = setInterval(() => {
            remaining -= 1;
            if (this.onReconnecting && remaining > 0) this.onReconnecting(remaining);
        }, 1000);

        this._retryTimer = setTimeout(() => {
            clearInterval(this._countdown);
            this.connect();
        }, this._retryDelay);

        // Exponential backoff with cap
        this._retryDelay = Math.min(this._retryDelay * 1.5, this._maxDelay);
    }

    sendCommand(action) {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ action }));
        } else {
            console.warn('[WS] Cannot send — WebSocket not open');
        }
    }

    destroy() {
        this._alive = false;
        clearTimeout(this._retryTimer);
        clearInterval(this._countdown);
        if (this.ws) this.ws.close();
    }
}

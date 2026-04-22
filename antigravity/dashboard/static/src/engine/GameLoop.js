/**
 * engine/GameLoop.js
 * 60FPS animation loop with error resilience and FPS tracking.
 */

export class GameLoop {
    constructor(worldRenderer, dashboardUI, interpolator) {
        this.renderer = worldRenderer;
        this.ui = dashboardUI;
        this.interpolator = interpolator;

        this.isRunning = false;
        this.lastTime = performance.now();

        // FPS tracking
        this._fpsFrames = 0;
        this._fpsTimer = 0;

        this.tick = this.tick.bind(this);
    }

    start() {
        if (this.isRunning) return;
        this.isRunning = true;
        this.lastTime = performance.now();
        requestAnimationFrame(this.tick);
        console.log('[GameLoop] Started');
    }

    stop() {
        this.isRunning = false;
        console.log('[GameLoop] Stopped');
    }

    tick(currentTime) {
        // Always re-queue the next frame even if stopped (renders idle scene)
        requestAnimationFrame(this.tick);

        try {
            const deltaTime = Math.min((currentTime - this.lastTime) / 1000, 0.1); // Cap delta at 100ms
            this.lastTime = currentTime;

            // FPS counter
            this._fpsFrames++;
            this._fpsTimer += deltaTime;
            if (this._fpsTimer >= 1.0) {
                this._fpsTimer = 0;
                this._fpsFrames = 0;
            }

            if (this.isRunning) {
                // Get interpolated state from Interpolator (handles 20Hz → 60FPS smoothing)
                const state = this.interpolator.getInterpolatedState(currentTime);

                if (state) {
                    this.renderer.renderFrame(state, deltaTime);
                    this.ui.update(state);
                } else {
                    this.renderer.renderEmpty(deltaTime);
                }
            } else {
                // Render idle scene (scene is still visible before engine start)
                this.renderer.renderEmpty(deltaTime);
            }
        } catch (e) {
            // CRITICAL: Never let an error break the game loop
            console.error('[GameLoop] Frame error (non-fatal):', e);
        }
    }
}

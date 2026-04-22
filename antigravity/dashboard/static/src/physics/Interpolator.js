/**
 * physics/Interpolator.js
 * Handles 60FPS dead-reckoning interpolation to smooth out the 20Hz backend data.
 */

export class Interpolator {
    constructor() {
        this.currentState = null;
        this.lastState = null;
        this.lastUpdateTime = 0;

        // Settings based on backend (20Hz = 50ms)
        this.expectedUpdateInterval = 0.05; // 50ms in seconds
    }

    updateServerState(newState) {
        if (!this.currentState) {
            this.currentState = newState;
            this.lastState = newState;
        } else {
            this.lastState = JSON.parse(JSON.stringify(this.currentState)); // Deep copy simple data
            this.currentState = newState;
        }
        this.lastUpdateTime = performance.now();
    }

    getInterpolatedState(currentTime) {
        if (!this.currentState) return null;

        // If we only have one state, return it
        if (!this.lastState || this.lastState.tick === this.currentState.tick) {
            return this.currentState;
        }

        // Calculate how much time has passed since the last server update (in seconds)
        const timeSinceUpdate = (currentTime - this.lastUpdateTime) / 1000.0;

        // Extrapolate (Dead Reckoning) using the velocity vector from the current state
        // We use the current state's speed and yaw to project its future position for smooth 60fps
        const ego = this.currentState.ego;

        // Predict ego position
        const predictedEgo = {
            ...ego,
            x: ego.x + ego.speed * Math.cos(ego.yaw) * timeSinceUpdate,
            y: ego.y + ego.speed * Math.sin(ego.yaw) * timeSinceUpdate
        };

        // Predict objects (NPCs and Pedestrians)
        const predictedObjects = this.currentState.objects.map(obj => {
            // we assume obj speed travels along its yaw
            const speed = obj.speed || 0;
            return {
                ...obj,
                x: obj.x + speed * Math.cos(obj.yaw) * timeSinceUpdate,
                y: obj.y + speed * Math.sin(obj.yaw) * timeSinceUpdate
            };
        });

        // The UI and Decision data doesn't physically interpolate, we just pass latest
        return {
            ...this.currentState,
            ego: predictedEgo,
            objects: predictedObjects
        };
    }
}

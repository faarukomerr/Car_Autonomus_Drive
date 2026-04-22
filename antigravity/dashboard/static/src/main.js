/**
 * main.js
 * Bootstrap the Antigravity Phase 5 modular frontend.
 * Wires up: WorldRenderer ← GameLoop → DashboardUI ← WebSocketManager → Interpolator
 */

import { Interpolator } from './physics/Interpolator.js';
import { WorldRenderer } from './render/WorldRenderer.js';
import { DashboardUI } from './ui/DashboardUI.js';
import { WebSocketManager } from './ai/WebSocketManager.js';
import { GameLoop } from './engine/GameLoop.js';

window.addEventListener('load', () => {
    console.log('[Antigravity] Initializing OS v2.0...');

    const canvasContainer = document.getElementById('canvas-container');

    // ─── 1. Instantiate all modules
    const interpolator = new Interpolator();
    const worldRenderer = new WorldRenderer(canvasContainer);
    const ui = new DashboardUI();
    const wsManager = new WebSocketManager(`ws://${window.location.host}/ws/sim`, interpolator);
    const gameLoop = new GameLoop(worldRenderer, ui, interpolator);

    // ─── 2. Start the animation loop immediately (renders idle scene)
    gameLoop.start();

    // ─── 3. WebSocket event bindings
    wsManager.onConnect = () => {
        console.log('[Main] WS connected — marking UI ready');
        ui.setConnected();
    };

    wsManager.onDisconnect = () => {
        ui.setDisconnected();
        ui.showStartOverlay(); // Show start overlay again on disconnect
    };

    wsManager.onReconnecting = (sec) => {
        ui.setReconnecting(sec);
    };

    // ─── 4. Expose controls globally (for HTML onclick handlers)
    window.ctrl = {
        startEngine() {
            wsManager.sendCommand('START_ENGINE');
            ui.showGearSelector();
        },
        drive() {
            wsManager.sendCommand('ENGAGE_DRIVE');
            ui.hideStartOverlay();
        },
        park() {
            wsManager.sendCommand('PARK');
            ui.showStartOverlay();
        },
    };

    // ─── 5. Bind DOM buttons
    const btnEngine = document.getElementById('btn-start-engine');
    if (btnEngine) btnEngine.addEventListener('click', window.ctrl.startEngine);

    const btnDrive = document.getElementById('btn-drive');
    if (btnDrive) btnDrive.addEventListener('click', window.ctrl.drive);

    const btnPark = document.getElementById('btn-park');
    if (btnPark) btnPark.addEventListener('click', window.ctrl.park);

    // ─── 6. Connect WebSocket
    wsManager.connect();

    console.log('[Antigravity] All systems initialized.');
});

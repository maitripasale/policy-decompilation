// One renderer per environment, all with the same signature:
//   draw(ctx, width, height, observation, { action, other, color, colors, actionNames })
import { drawAcrobot } from "./acrobot.js";
import { drawCartPole } from "./cartpole.js";
import { drawMountainCar } from "./mountaincar.js";

const RENDERERS = {
  "CartPole-v1": drawCartPole,
  "Acrobot-v1": drawAcrobot,
  "MountainCar-v0": drawMountainCar,
};

// Steps per second at 1x speed: real time for CartPole (0.02 s steps),
// faster than real time for the slower simulators so episodes stay watchable.
export const STEP_RATE = { "CartPole-v1": 50, "Acrobot-v1": 15, "MountainCar-v0": 30 };

/** "MountainCar-v0_v2" (retrained agents) -> "MountainCar-v0" (the game). */
export const baseEnv = (envId) => String(envId).split("_")[0];

export function rendererFor(envId) {
  const fn = RENDERERS[baseEnv(envId)];
  if (!fn) throw new Error(`No renderer for ${envId}`);
  return fn;
}

export { fitCanvas, themeColors } from "./canvas.js";

// "About" tab: what the explorer shows, how to read it, and its limits.
import { $ } from "../util/dom.js";
import { env } from "../state.js";

export function renderAbout() {
  const e = env();
  $("#aboutPanel").innerHTML = `
    <h3>What you are looking at</h3>
    <p>A small neural network was trained by reinforcement learning to play ${e ? e.title : "a game"}.
       Its decisions come from a few hundred to a few thousand numbers (weights), which a person cannot read.
       <b>Policy decompilation</b> turns that network into ordinary Python code that makes the same decisions.</p>
    <h3>The two ways of getting code</h3>
    <ul>
      <li><b>Decision tree (imitation).</b> Watch the network play, then fit if/else rules that copy its moves.
          Short and readable, but a copy from the outside: it is never exactly the network.</li>
      <li><b>Reading the weights.</b> Each ReLU neuron is either off, on, or switching. Neurons that are provably
          always off or always on for every possible input (interval bound propagation over the box below) are folded
          away; the rest become one line of code each. The result is <b>exactly</b> the network, by construction,
          for every input in the box, not only for the games that were tested.</li>
    </ul>
    <h3>How to read the replay</h3>
    <ul>
      <li>Both games start from the same position (the game seed). On the left the network drives; on the right the program drives.</li>
      <li>Red ticks on the timeline mark steps where the two would choose different moves. Tick
          “follow the program's game” to see them on the right-hand game instead.</li>
      <li>A single different move can change the whole game, which is why “games matched at every step” is the strict test.</li>
    </ul>
    <h3>Limits</h3>
    <ul>
      <li><b>Proof box.</b> ${e ? e.bounds_note : ""} The program is proven exact only inside this box.</li>
      <li><b>Floating point.</b> The network runs in 32-bit floats; the program computes in 64-bit. When the network's two
          best outputs are equal up to 32-bit rounding (common for poorly trained agents, e.g. MountainCar agents 1 and 2),
          the network picks the first action by index and the program may pick the other. These are reported as
          <i>float32 ties</i> in “Where programs fail”.</li>
      <li><b>Exact is not short.</b> Exact programs have one line per switching neuron and can be long. Rounding and
          simplification shorten them but are lossy: see “Size vs faithfulness”.</li>
      <li><b>Training is not always successful.</b> MountainCar agent 1 never learned the task and agent 2 only partly;
          they are kept because decompilation must work for whatever the network does, good or bad.
          The “MountainCar v2” tab shows agents retrained for longer (same network size): all three reach the flag.</li>
      <li>The hand-written baseline rules were written before any result was seen and were not tuned.</li>
    </ul>
    <h3>Where the numbers come from</h3>
    <p>Every table and chart is read from <code>results/&lt;env&gt;/seed&lt;k&gt;/results.json</code> and
       <code>analysis.json</code>, produced by <code>benchmark.py</code> and <code>analyze.py</code>.
       Replays and checks are computed live by the backend with the real trained networks from <code>models/</code>.</p>`;
}

## Link 3: what a camera keeps of the pulse (simulation)

All videos in this section are simulated. Figure @fig-simulated shows two of them, and Figure @fig-camera summarises {{camera:videos}} videos of {{camera:people}} people.

![Figure @fig-simulated. Two simulated videos: a still hand with a clear pulse (top) and a restless hand with a weak pulse (bottom). For this public copy the picture of the hand is drawn; the results below come from videos made with real images.](figures/10_simulated_video.png)

![Figure @fig-camera. Simulated videos. Left: share with a heart rate within 5 beats per minute of the truth. Right: median correlation of the recovered wave with the true wave.](figures/11_camera_limits.png)

A useless method does not score zero here. Videos without any pulse are "right" in {{camera:right_by_luck|pct}} of the cases, because heart rates at rest are similar. Only values clearly above this line count.

With small movements and a pulse of 0.1% of the brightness, {{camera:right.small movements.0.1%|pct}} of the heart rates are right; with 0.5% all of them are. A restless hand needs far more: {{camera:right.restless hand.0.1%|pct}} at 0.1% and {{camera:right.restless hand.0.5%|pct}} at 0.5%. The shape of the wave needs a stronger pulse than the heart rate. At 0.1% and small movements the median correlation is {{camera:correlation.small movements.0.1%|.2f}}.

**Quality limit.** The demo shows a heart rate only if the signal quality is at least 0.40. In the simulation, {{camera:quality_threshold.0.40.right_if_shown|pct}} of the values above this limit were right. The price is that only {{camera:quality_threshold.0.40.videos_shown|pct}} of all simulated videos, which include many with little or no pulse, pass it. The limit was chosen on these same videos, so real videos may behave differently.

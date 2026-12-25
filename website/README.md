# Website

The pages at <https://emotion-expression-projects.vercel.app>. `npm install && npm run build` writes them to `public/`.

The top of `src/index.html` runs both projects on the visitor's camera, inside the browser. No picture is sent anywhere.

- `src/live/face.js` is Project A: MTCNN face detector, alignment, ResNet-18, Grad-CAM. The networks in `models/` were converted
  from the delivered PyTorch weights. On 40 pictures, each with two detector settings, it gave the same answers as the Python program.
- `src/live/hand.js` is Project B: hand region, vein map, hand tracking, pulse. On 16 simulated videos its heart rate was within
  1.2 beats per minute of the true one. It names no emotion.
- For an ordinary camera the pulse check is stricter than in the project (`MIN_CLEAR`). It was set on 64 simulated videos and checked
  on 48 new ones: it showed a heart rate for 15 of the 36 with a pulse, all within 5 beats per minute, and for none of the 12 without.

Neither part has been validated on real people with ordinary cameras.

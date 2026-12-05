# Lost in Handwriting

A distortion lab for the neural network from class (AI, Classes 7–8 homework: "Vibe-code a tool to
understand our neural network", due 3 Dec 2026). Same idea as my MA thesis (one message in two
versions, native and with a learner error), applied to the class network: one digit in two versions,
clean and slightly distorted (moved, tilted, blurred…) in a way a person would still read
correctly, and what the network makes of each.

**To use it: open `index.html` in a browser.** One self-contained file (about 520 KB): the trained
weights and 1,000 MNIST test digits are inside it, the network runs in the browser, nothing is sent
anywhere. English/Polish switch top right.

## What is on the page

1. **The lab.** Draw a digit (or pick a real MNIST test digit), distort it with six sliders (move
   sideways, tilt, pen width, blur, missing ink, stray ink), compare the 28 × 28 inputs and the 10
   softmax probabilities, clean (dark blue-grey) vs distorted (violet), on a sage ground.
2. **Inside.** The 64 hidden ReLU neurons for both versions; click one to see its 784 weights as a
   28 × 28 map and ink × weights for each version (why its activation changed), plus which outputs it
   votes for.
3. **Breaking point.** For your digit: the network's confidence as each slider goes from end to end.
4. **1,000 digits.** Every distortion on 1,000 test digits (100 per class), computed live; plus accuracy vs
   number of mild distortions (0–6), the analogue of the thesis error-density items.
5. **Lessons**, filled in from the live results.

## The network

Exactly the class notebook's model: `Dense(64, relu, input 784) → Dense(10, softmax)`,
categorical cross-entropy, `Adam()`, batch 128, 20 epochs, `validation_split=0.1`, inputs divided
by 255. The weights in the page come from `train_numpy.py`, which repeats that recipe in plain NumPy
(Keras defaults: Glorot-uniform init, Adam 0.001/0.9/0.999/1e-7, last 10 % as validation):
**97.35 % on the 10,000 test digits** (seed 42). The browser forward pass reproduces the Python
accuracy on the 1,000-digit subset exactly (97.1 %).

To use the network trained in Colab instead: add the cell shown in the page footer at the end of the
class notebook, run it, and load the downloaded `our_network.json` with the footer button.

## Files

```
index.html          the tool (built; open this)
page_template.html  the page source with placeholders for the data
build_page.py       bakes model/ into the template -> index.html (standard library only)
train_numpy.py      trains the class network in NumPy -> model/ (needs numpy)
model/              weights.f32.gz, digits.u8.gz (1,000 test digits), meta.json (accuracy, history)
data/mnist.npz      MNIST, the file keras.datasets.mnist.load_data() downloads (sha256 731c5ac6...)
```

Rebuild after editing the page: `python3 build_page.py`. Retrain: `python train_numpy.py` (about
15 s), then rebuild.

## Showing it in class (about 2 minutes)

1. Hero: the notebook's own test seven, moved 4 px to the right, is read as a 5 (94 %).
2. Lab: draw a digit, move "Move sideways" slowly; watch the violet bars and the verdict flip.
3. Inside: the auto-selected neuron. Its weights are tied to pixel positions, so the shifted ink
   lands on different weights. That is the point of a dense network: no idea of shape.
4. 1,000 digits: a 3 px shift drops accuracy from 97 % to about 53 %; blur barely matters; accuracy
   falls with the number of distortions (97 → 91 → 81 → 71 → 62 → 54 → 50 %).
5. Link to the thesis: some error types hurt more than others, and errors add up (RQ2); the big LLMs
   in my pilot were far more forgiving than this 50,890-parameter network.

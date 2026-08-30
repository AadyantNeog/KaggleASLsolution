# ASL Fingerspelling Recognition: Architecture and Implementation Notes

These notes explain the complete architecture used in this repository, starting from the input landmark sequence and ending with the final TensorFlow Lite prediction. The goal is to explain not only **what** every component does, but also **why it is present**, what tensor enters it, what tensor leaves it, and how it differs from a conventional image or language Transformer.

The repository implements the first-place solution to the Google ASL Fingerspelling Recognition Kaggle competition. The core model is a landmark-to-text encoder-decoder system:

```text
MediaPipe landmark sequence
        ↓
spatial and short-term motion feature extraction
        ↓
Squeezeformer-style temporal encoder
        ↓
character-level Transformer decoder
        ↓
predicted fingerspelled phrase
```

Around this core model are several important supporting ideas:

- separate global and body-part feature branches;
- a backward decoder used only during training;
- a confidence head trained using out-of-fold recognition quality;
- landmark-aware and sequence-aware data augmentation;
- two independently trained final models combined as an ensemble;
- manual PyTorch-to-TensorFlow weight transfer and TensorFlow Lite export.

## Reading map

- **Sections 1–3:** task intuition, notation, and the complete architecture.
- **Sections 4–8:** input preparation, the dual feature paths, and a detailed explanation of the unusual Conv2D stem.
- **Sections 9–15:** every component inside the Squeezeformer encoder.
- **Sections 16–22:** tokenization, forward and backward decoders, confidence prediction, and losses.
- **Sections 23–29:** augmentation, optimization, inference, ensembling, and TFLite deployment.
- **Sections 30–35:** shape reference, design rationale, implementation caveats, glossary, source map, and final mental model.

---

## 1. Problem formulation and central intuition

The input is not raw video. MediaPipe has already converted every video frame into a collection of anatomical landmarks. A landmark is a tracked point such as a fingertip, wrist, facial point, elbow, or shoulder. Each point has `x`, `y`, and `z` coordinates.

The task is therefore a sequence-to-sequence problem:

```text
Sequence of landmark configurations → sequence of characters
```

Fingerspelling contains two complementary kinds of information.

### 1.1 Local information

Nearby frames describe short movements and transitions. A letter may be identified not only by a stable handshape, but also by how the hand enters or leaves that shape. Local temporal convolution is well suited to detecting these short, repeated motion patterns.

### 1.2 Global information

A character can also depend on frames that are much farther away. The complete sequence provides context about character order, ambiguous handshapes, signing rhythm, and phrase structure. Self-attention is useful because it allows any frame to directly exchange information with any other frame.

### 1.3 Output-language information

The output characters are not independent. Addresses, URLs, phone numbers, words, punctuation, and repeated character patterns all have structure. An autoregressive Transformer decoder learns this character-level structure while also aligning its predictions with the encoded visual sequence.

The architecture therefore divides the work as follows:

```text
Conv2D stem       → local landmark structure + very short motion
Squeezeformer     → local temporal motion + global frame context
Transformer decoder → character alignment + output-sequence context
```

---

## 2. Notation and principal dimensions

The following notation is used throughout these notes.

| Symbol | Meaning |
|---|---|
| `B` | Batch size |
| `T` | Original number of frames in one sequence |
| `T′` | Number of frames presented to the model; normally 384 during training |
| `L` | Number of selected landmarks; 130 |
| `Lₚ` | Number of landmarks in one body part |
| `D` | Encoder hidden dimension; 208 |
| `H` | Number of encoder attention heads; 4 |
| `Dₕ` | Dimension per attention head; `208 / 4 = 52` |
| `P` | Maximum target length; 33 positions |
| `V` | Vocabulary size; 63 tokens |

The final configuration is mainly defined in `configs/cfg_2.py`.

| Model property | Final value |
|---|---:|
| Selected landmarks | 130 |
| Coordinate channels | 3 (`x`, `y`, `z`) |
| Maximum input length | 384 frames |
| Encoder hidden dimension | 208 |
| Squeezeformer blocks | 14 |
| Encoder attention heads | 4 |
| Encoder head dimension | 52 |
| Temporal convolution kernel | 51 |
| Feed-forward expansion factor | 1 |
| Transformer decoder layers | 2 |
| Decoder feed-forward width | 512 |
| Vocabulary size | 63 |
| Maximum target positions | 33 |

---

## 3. End-to-end architecture

```mermaid
flowchart TD
    A[Input landmarks<br/>B × T × 130 × 3] --> B[Global normalization<br/>fill missing values]
    B --> C[Resize or pad<br/>B × 384 × 130 × 3 + mask]

    C --> D1[All-landmark Conv2D stem<br/>B × 384 × 208]
    C --> E1[Left hand stem<br/>B × 384 × 52]
    C --> E2[Right hand stem<br/>B × 384 × 52]
    C --> E3[Face stem<br/>B × 384 × 52]
    C --> E4[Pose stem<br/>B × 384 × 52]

    E1 --> F[Concatenate part features<br/>B × 384 × 208]
    E2 --> F
    E3 --> F
    E4 --> F
    D1 --> G[Add global and part features]
    F --> G

    G --> H[Squeezeformer encoder ×14<br/>B × 384 × 208]
    H --> I[Forward Transformer decoder ×2]
    I --> J[63-way character logits]
    J --> K[Predicted phrase]

    H --> L[Confidence head<br/>B × 1]
    K --> M{Confidence below 0.15<br/>or fewer than 15 frames?}
    L --> M
    M -->|No| N[Use predicted phrase]
    M -->|Yes| O[Use dummy phrase]
    N --> P[Final text]
    O --> P

    subgraph Training_only[Training only]
        H --> Q[Backward decoder ×2<br/>reversed frames and phrase]
        J --> R[Forward cross-entropy]
        Q --> S[Backward cross-entropy]
        L --> T[Confidence BCE]
        R --> U[Combined loss]
        S --> U
        T --> U
    end
```

The most important structural observation is that the encoder retains one output vector per frame:

```math
[B,T',130,3]\rightarrow[B,T',208].
```

The decoder is the component that converts those many frame representations into a shorter sequence of characters:

```math
[B,T',208]\rightarrow[B,\leq33].
```

---

## 4. Input data

### 4.1 Original competition representation

The original Kaggle data contains 543 MediaPipe landmarks from four types:

- face;
- left hand;
- right hand;
- pose.

Every landmark has three coordinates, producing 1,629 coordinate columns per frame. This solution does not use all 543 points. An external preprocessing notebook selects 130 landmarks and saves them in a compact NumPy representation.

The repository expects one sequence to initially have shape:

```math
[T,390],
```

because:

```math
130\text{ landmarks}\times3\text{ coordinates}=390.
```

The exact selected landmark identities are listed in `selected_columns` inside `datamount/train_landmarks_npy/inference_args.json`. That file is generated by the external preprocessing workflow and is not included in the current workspace.

### 4.2 Reshaping

The coordinates are reshaped from:

```math
[T,390]
```

to:

```math
[T,130,3].
```

After batching, the model receives:

```math
[B,T,130,3].
```

The last dimension is `(x, y, z)`.

---

## 5. Global preprocessing

The preprocessing code is in `data/ds_2.py`.

### 5.1 Global coordinate normalization

For each example, the code gathers all non-missing coordinate values and calculates one mean and standard deviation for each coordinate channel. It then applies:

```math
x'_{t,l,c}=\frac{x_{t,l,c}-\mu_c}{\sigma_c}.
```

Here:

- `t` identifies a frame;
- `l` identifies a landmark;
- `c` identifies `x`, `y`, or `z`.

This normalization reduces differences caused by camera framing, signer position, and the raw numerical scale of each coordinate axis. It is global within one example, so it still preserves meaningful relationships between body parts and changes over time.

### 5.2 Missing landmarks

MediaPipe sometimes cannot detect a hand, finger, face region, or pose point. Those coordinates appear as `NaN` values. Missing values are excluded from the normalization statistics and replaced with zero afterward.

Because normalized features have approximately zero mean, zero is a relatively neutral missing-value representation. The model can also learn that a repeated group of zeros indicates detection failure.

### 5.3 Resizing and padding

Training requires examples in a batch to have the same number of frames.

- If a sequence is longer than 384 frames, it is resampled to 384.
- If it is shorter, zero-valued frames are appended at the end.
- A frame mask marks real frames with `1` and padded frames with `0`.

The outputs are:

```math
X\in\mathbb{R}^{B\times384\times130\times3}
```

and:

```math
M\in\{0,1\}^{B\times384}.
```

The mask is important because padding must not affect attention, convolutional BatchNorm statistics, or later normalization.

---

## 6. Dual-path frame feature extraction

The feature extractor converts the raw landmark arrangement at each time step into a 208-dimensional encoder token. It uses two complementary paths:

1. an all-landmark path;
2. four body-part-specific paths.

Their outputs are combined as:

```math
E_{\text{frame}}
=
E_{\text{all}}
+
\operatorname{Concat}
(E_{\text{LH}},E_{\text{RH}},E_{\text{face}},E_{\text{pose}}).
```

This feature extractor is implemented in `models/mdl_2_pt.py`.

### 6.1 Why have an all-landmark branch?

The global branch sees all 130 landmarks together after sequence-level normalization. It can preserve relationships such as:

- the location of a hand relative to the face;
- whether a hand is raised or lowered;
- left-versus-right body relationships;
- broad signer motion;
- interactions between hands, face, and pose.

These relationships would be partly removed if every body part were independently centered and standardized.

### 6.2 Why have separate body-part branches?

For the part branches, left hand, right hand, face, and pose landmarks are separately extracted. Each part is normalized within every frame across its own landmarks:

```math
\tilde{x}^{(p)}_{t,l,c}
=
\frac{x^{(p)}_{t,l,c}-\mu^{(p)}_{t,c}}
{\sigma^{(p)}_{t,c}}.
```

This makes the representation less sensitive to the part's absolute position and scale. For example, the left-hand branch can concentrate on handshape even when the hand is at a different position in the frame.

The two paths therefore offer complementary information:

```text
All-landmark branch → relative body position and global motion
Part branches       → normalized local shape of each body part
```

The model does not have to choose one coordinate system. It receives both and learns how to combine them.

---

## 7. Conv2D landmark stem in detail

This is the most unconventional part of the architecture, because Conv2D is usually introduced using RGB images.

### 7.1 The RGB-image analogy

A normal image is arranged as:

```math
[C,H,W]=[3,\text{height},\text{width}],
```

where the three channels are red, green, and blue. The convolutional kernel moves over image height and width while reading all three channels.

The landmark model rearranges its input from:

```math
[B,T,L,3]
```

to:

```math
[B,3,T,L].
```

The analogous axes are:

| RGB image | Landmark model |
|---|---|
| Channels: red, green, blue | Channels: `x`, `y`, `z` |
| Height: image row | Height: frame/time index |
| Width: image column | Width: landmark index |

The convolution is **not** moving through the geometric `x-y` plane. The coordinate values are channels, just as RGB intensities are channels in an image. The axes over which the kernel moves are time and landmark index.

### 7.2 What one kernel sees

The stem uses:

```text
Conv2D
input channels: 3
output channels: 32
kernel: (3 frames, 3 landmarks)
stride: (1 frame, 2 landmarks)
padding: (1, 1)
```

At output location `(t, l)`, one filter sees approximately:

```text
                         Landmark index

                     l−1       l       l+1

Frame t−1          (x,y,z)  (x,y,z)  (x,y,z)
Frame t            (x,y,z)  (x,y,z)  (x,y,z)
Frame t+1          (x,y,z)  (x,y,z)  (x,y,z)
```

This patch contains:

```math
3\text{ coordinate channels}
\times3\text{ frames}
\times3\text{ landmarks}
=27
```

input values.

One filter has 27 learned weights and combines the patch into one scalar:

```math
y_{o,t,j}
=
\sum_{c=1}^{3}
\sum_{\Delta t=-1}^{1}
\sum_{\Delta l=-1}^{1}
W_{o,c,\Delta t,\Delta l}
X_{c,t+\Delta t,2j+\Delta l}.
```

The factor `2j` appears because the stride along the landmark axis is 2.

This scalar is one hidden unit for one output filter at one output position. However, the model has 32 different filters, not one. Therefore every output position receives a 32-dimensional vector of learned local features.

### 7.3 What can the filters learn?

Different filters can specialize in different patterns, for example:

- changes in coordinates between the previous and next frame;
- a local finger-joint configuration;
- horizontal or vertical motion;
- movement toward or away from the camera;
- a transition into a handshape;
- simultaneous movement of nearby landmark indices;
- characteristic patterns of missing landmarks.

A rough motion-sensitive filter could learn negative weights for the previous frame and positive weights for the next frame, making its output resemble a temporal difference:

```math
\text{next position}-\text{previous position}.
```

The model is not explicitly told to learn velocity or handshape. These useful patterns arise because the weights are optimized for character recognition.

### 7.4 What does landmark adjacency mean?

The kernel treats neighboring positions in the selected landmark list as neighbors. This is not the same as convolving over a true two-dimensional anatomical surface or graph.

Landmark ordering often places related hand or face points near one another, but it is still a one-dimensional list. Two consecutive indices are not guaranteed to be the closest points in physical space. The separate body-part branches reduce this problem because a convolution inside a hand-only or face-only list is less likely to cross unrelated anatomical groups.

This is an important design trade-off:

- a graph neural network could model the explicit anatomical graph more directly;
- the ordered-landmark Conv2D is simpler, fast, portable to TFLite, and still provides a useful local inductive bias.

### 7.5 Output shape of the all-landmark Conv2D

The all-landmark input is:

```math
[B,3,T',130].
```

Because the time stride is 1, the number of frame positions is preserved. Because the landmark stride is 2, 130 positions become 65:

```math
[B,3,T',130]
\rightarrow
[B,32,T',65].
```

BatchNorm and SiLU do not change the shape.

The output is rearranged to:

```math
[B,T',65,32]
```

and the last two dimensions are flattened:

```math
[B,T',65,32]
\rightarrow
[B,T',2080].
```

Finally, a fully connected layer projects 2,080 features down to 208:

```math
[B,T',2080]
\rightarrow
[B,T',208].
```

The Conv2D filters are local, but the fully connected layer mixes detections from every output landmark position. Consequently, one 208-dimensional frame token can summarize the entire processed frame. Because the Conv2D kernel also spans time, the token aligned with frame `t` already includes short-term evidence from approximately `t−1`, `t`, and `t+1`.

### 7.6 Output shapes of the part stems

For a body part containing `Lₚ` landmarks:

```math
[B,3,T',L_p]
\rightarrow
[B,32,T',\lceil L_p/2\rceil]
```

then:

```math
[B,T',32\lceil L_p/2\rceil]
\rightarrow
[B,T',52].
```

The outputs are:

```text
Left hand  → [B, T′, 52]
Right hand → [B, T′, 52]
Face       → [B, T′, 52]
Pose       → [B, T′, 52]
```

Concatenating them gives:

```math
[B,T',52+52+52+52]
=
[B,T',208].
```

---

## 8. Feature fusion

The global branch and concatenated part branches both produce tensors of shape:

```math
[B,T',208].
```

They are combined by elementwise addition:

```math
H^{(0)}=E_{\text{all}}+E_{\text{parts}}.
```

The output remains:

```math
H^{(0)}\in\mathbb{R}^{B\times T'\times208}.
```

Addition is cheaper than concatenating the two 208-dimensional representations into 416 dimensions. It also encourages the two paths to produce compatible descriptions of the same frame. The following encoder can then refine their combined information without increasing its hidden width.

---

## 9. Squeezeformer encoder

The encoder receives:

```math
H^{(0)}\in\mathbb{R}^{B\times T'\times208}
```

and applies 14 repeated hybrid blocks. Its output has the same shape:

```math
H^{(14)}\in\mathbb{R}^{B\times T'\times208}.
```

No frame-level pooling is performed. Each frame remains represented by one 208-dimensional hidden state.

### 9.1 Why Squeezeformer?

Squeezeformer was designed for automatic speech recognition. Speech and fingerspelling share an important structural property: both are long temporal signals that must be converted into shorter symbol sequences.

Like Conformer, Squeezeformer combines:

- attention, which provides global context;
- convolution, which provides a strong local temporal bias;
- feed-forward layers, which transform features independently at each position.

The final repository model uses a Squeezeformer-style block but not the complete original Squeezeformer macro-architecture. In particular, it does not use the original temporal U-Net downsampling and recovery structure.

### 9.2 One encoder block

One block applies the following sequence:

```text
4-head self-attention with RoPE
        ↓
feed-forward module
        ↓
temporal convolution module
        ↓
feed-forward module
```

Each submodule has:

- a learnable channelwise scale and bias before the submodule;
- a residual connection;
- LayerNorm after the residual addition.

A simplified mathematical description is:

```math
\begin{aligned}
h_1 &= \operatorname{LN}
\left(h+\operatorname{MHSA}(a_1\odot h+b_1)\right),\\
h_2 &= \operatorname{LN}
\left(h_1+\operatorname{FFN}_1(a_2\odot h_1+b_2)\right),\\
h_3 &= \operatorname{LN}
\left(h_2+\operatorname{Conv}(a_3\odot h_2+b_3)\right),\\
h_4 &= \operatorname{LN}
\left(h_3+\operatorname{FFN}_2(a_4\odot h_3+b_4)\right).
\end{aligned}
```

The learned scales begin at one and the learned biases begin at zero, so they initially act like identity transformations.

---

## 10. Encoder self-attention

### 10.1 Input and output

Self-attention receives:

```math
H\in\mathbb{R}^{B\times T'\times208}
```

and produces:

```math
H_{\text{attn}}\in\mathbb{R}^{B\times T'\times208}.
```

The shape is unchanged, but every frame representation can now contain information from every other real frame.

### 10.2 Queries, keys, and values

The hidden states are linearly projected into:

```math
Q=HW_Q,\qquad K=HW_K,\qquad V=HW_V.
```

Initially, each has shape:

```math
[B,T',208].
```

They are split across four heads:

```math
[B,4,T',52].
```

Each head can learn a different temporal relationship. One head might focus on nearby transitions, another on repeated handshapes, and another on wider phrase-level dependencies.

### 10.3 Attention computation

For each head:

```math
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{52}}+\text{mask}
\right)V.
```

The attention-score tensor has shape:

```math
[B,4,T',T'].
```

It contains, for each head, a score connecting every query frame to every key frame.

The frame mask prevents real frames from using padded positions. The softmax operation is explicitly upcast to float32 for numerical stability before being converted back to the working precision.

### 10.4 Why attention helps

The visual evidence for one character can be distributed across multiple moments:

- the hand approaching a shape;
- the stable handshape itself;
- motion leaving the shape;
- nearby characters that disambiguate it.

Self-attention lets a frame directly gather evidence from all of these positions instead of waiting for information to propagate through many local convolutional layers.

---

## 11. Rotary positional encoding

Attention without positional information does not know whether one frame comes before or after another. The final encoder uses Rotary Positional Encoding, or RoPE, borrowed from the LLaMA implementation.

RoPE rotates pairs of query and key dimensions according to temporal position. The dot product between a rotated query and key then reflects relative positional separation.

Conceptually, RoPE helps the model distinguish relationships such as:

- a similar handshape appeared five frames earlier;
- the next transition occurs much later;
- two observations are nearby versus far apart.

The model creates a fixed sine/cosine cache for up to 384 positions. These values are not learned and are reused in all 14 encoder blocks.

The smaller first-round model differs here: it uses Transformer-XL-style relative sinusoidal attention with learned `u` and `v` biases. The final model replaces that attention implementation with a simpler LLaMA-style RoPE mechanism.

---

## 12. Encoder feed-forward modules

Every encoder block contains two feed-forward modules. Each one receives and returns:

```math
[B,T',208].
```

The sequence is:

```text
Linear 208 → 208
SiLU
Dropout
Linear 208 → 208
Dropout
```

Most Transformers expand their feed-forward hidden width to roughly four times the model dimension. This model uses an expansion factor of one, so the intermediate width remains 208.

This is an efficiency decision. It reduces parameter count and computation, allowing the architecture to use 14 hybrid blocks while remaining small enough for TensorFlow Lite deployment. Attention and temporal convolution carry much of the modeling burden, so an extremely wide feed-forward network is not essential.

The feed-forward network is applied independently at every frame. It mixes the 208 feature channels but does not directly mix different time positions.

---

## 13. Squeezeformer temporal convolution module

The encoder's Conv1D module is separate from the earlier Conv2D stem.

By the time this module is reached, there is no explicit landmark axis. The landmarks have already been compressed into a 208-dimensional token for each frame.

The module receives:

```math
[B,T',208]
```

and temporarily transposes it to:

```math
[B,208,T'].
```

It applies:

```text
Pointwise Conv1D: 208 → 416
        ↓
GLU gate: 416 → 208
        ↓
Depthwise temporal Conv1D, kernel 51
        ↓
BatchNorm
        ↓
SiLU
        ↓
Pointwise Conv1D: 208 → 208
        ↓
Dropout
```

### 13.1 First pointwise convolution

A kernel-1 Conv1D does not inspect neighboring frames. It mixes feature channels within every frame:

```math
[B,208,T']\rightarrow[B,416,T'].
```

### 13.2 GLU gate

The 416 channels are split into two 208-channel tensors, `A` and `B`:

```math
\operatorname{GLU}(A,B)=A\odot\sigma(B).
```

The sigmoid of `B` acts as a learned gate controlling which values in `A` pass through.

The output is:

```math
[B,208,T'].
```

### 13.3 Depthwise temporal convolution

The depthwise convolution uses kernel size 51. Each feature channel receives its own temporal filter:

```math
[B,208,T']\rightarrow[B,208,T'].
```

An output around frame `t` can directly use approximately frames:

```text
t−25, ..., t, ..., t+25
```

Depthwise convolution is efficient because it does not mix different channels. The pointwise convolutions before and after it perform channel mixing.

### 13.4 BatchNorm and masking

The implementation reshapes the convolution output and applies BatchNorm only to real, unpadded frames. Padded positions are returned as zeros. This prevents padding from changing BatchNorm statistics.

### 13.5 Difference between the two convolution stages

| Component | Axes convolved | Main role |
|---|---|---|
| Initial Conv2D stem | time × landmark index | Local landmark configurations and three-frame motion |
| Encoder Conv1D | time only | Longer-range local temporal patterns over learned frame features |

Self-attention then provides unrestricted global temporal communication.

---

## 14. Residual connections and normalization

A residual connection adds a submodule's input back to its output:

```math
y=x+F(x).
```

This helps deep networks preserve information and allows gradients to travel through many layers. Without residual paths, training 14 repeated blocks would be more difficult.

LayerNorm is applied after each residual addition, making this a post-LayerNorm design. LayerNorm normalizes each token across its 208 features and does not mix different frames.

The code also gathers real frame positions before applying LayerNorm and feed-forward processing, then scatters them back into the padded batch tensor. This is another measure that keeps padded frames from contaminating the computation.

---

## 15. Encoder output

After 14 blocks, the encoder output is:

```math
H_{\text{enc}}\in\mathbb{R}^{B\times T'\times208}.
```

This tensor is sometimes called the encoder memory because the decoder repeatedly reads from it through cross-attention.

The same encoder output is also used by:

- the training-only backward decoder;
- the confidence head.

---

## 16. Target vocabulary and tokenization

The competition defines 59 visible characters. The model adds four special tokens.

| Token IDs | Meaning |
|---:|---|
| `0–58` | Visible characters |
| `59` | PAD token |
| `60` | BOS/start token |
| `61` | EOS/end token |
| `62` | Decoder-mask token |

The dataset converts a phrase into character IDs, truncates it if necessary, appends EOS, and pads it to 33 positions.

For example:

```text
Phrase:  cat
Target:  c a t EOS PAD PAD ...
```

The BOS token is not stored as part of the target. It is inserted when the target is shifted to create the decoder input.

---

## 17. Forward Transformer decoder

The decoder is a two-layer Hugging Face `Speech2TextDecoder` configured for this task. It is not using a pretrained speech-recognition checkpoint; only the decoder architecture and configuration class are reused.

The decoder receives:

1. encoder memory:

   $$
   [B,T',208];
   $$

2. the encoder frame mask:

   $$
   [B,T'];
   $$

3. decoder token IDs:

   $$
   [B,P].
   $$

Each decoder layer contains:

```text
causal self-attention
        ↓
cross-attention to encoder memory
        ↓
feed-forward network
```

### 17.1 Token embeddings and positional encoding

Integer character IDs are mapped to vectors:

```math
[B,P]\rightarrow[B,P,208].
```

The Speech2Text decoder also adds its sinusoidal target-position embeddings so it knows the order of generated characters.

### 17.2 Causal self-attention

At character position `i`, causal self-attention may inspect only positions up to `i`. It cannot look at future correct characters.

This teaches the decoder character-level output structure such as:

- common letter transitions;
- URL fragments;
- number patterns;
- punctuation placement;
- repetitions and likely continuations.

The output remains:

```math
[B,P,208].
```

### 17.3 Cross-attention

Cross-attention lets the decoder retrieve visual evidence from the encoder. A useful mental model is: **the decoder asks, and the encoder answers**.

- Decoder states are the queries: `[B, P, 208]`.
- Encoder frame states are the keys and values: `[B, T′, 208]`.
- The encoder frame mask prevents retrieval from padded frames: `[B, T′]`.

They are projected as:

```math
Q=H_{\text{dec}}W_Q,
\qquad
K=H_{\text{enc}}W_K,
\qquad
V=H_{\text{enc}}W_V.
```

With four heads, every decoder position scores every encoder frame:

```math
[B,4,P,T'].
```

Softmax turns these scores into frame weights, and the weighted encoder values are combined into:

```math
[B,P,208].
```

Thus every character position learns a soft alignment to the relevant temporal region. During inference, its query also contains the previously generated character context. Cross-attention can inspect the complete video; only decoder self-attention is causal. Its output is a context representation—not character logits—and is passed through the residual path, FFN, and later the 63-token output head.

### 17.4 Decoder feed-forward network

The decoder FFN expands from 208 to 512 and projects back:

```math
[B,P,208]
\rightarrow
[B,P,512]
\rightarrow
[B,P,208].
```

### 17.5 Language-model output head

The final linear layer maps every decoder state to 63 vocabulary logits:

```math
[B,P,208]
\rightarrow
[B,P,63].
```

A logit is an unnormalized score. Cross-entropy compares these logits to the correct token IDs during training.

---

## 18. Teacher forcing and decoder-input masking

During training, the target sequence is shifted right:

```text
Target:        h e l l o EOS
Decoder input: BOS h e l l o
```

This procedure is called teacher forcing because the decoder receives the correct previous character rather than its own previous prediction.

Teacher forcing makes optimization easier, but creates a mismatch: at inference time, one incorrect prediction becomes the input to the next step. To reduce the decoder's dependence on perfect history, the repository replaces 20% of decoder-input labels with token 62 during training. The target remains unchanged.

Conceptually:

```text
Clean decoder input:  BOS h e l l o
Corrupted input:      BOS h MASK l MASK
Required target:          e l    l o
```

This behaves like denoising training for the character decoder and improves robustness to its own mistakes.

---

## 19. Backward decoder

The final PyTorch model contains a second decoder used only during training.

The encoder sequence is reversed in time:

```math
[B,T',208]\rightarrow[B,T',208].
```

The phrase characters are also reversed while EOS remains at the end:

```text
Forward target:   c a t EOS
Backward target:  t a c EOS
```

The backward decoder produces:

```math
Z_{\text{bwd}}\in\mathbb{R}^{B\times P\times63}.
```

### Why use a backward decoder?

The forward decoder may encourage the encoder to emphasize information useful for left-to-right recognition. The backward decoder forces the same encoder to preserve information that supports reconstruction in the opposite direction.

This provides bidirectional supervision without using two separate encoders. It can make the shared encoder representation more complete and reduce the chance that useful evidence is organized only for one decoding direction.

The backward decoder is not exported to the final TFLite model. Its purpose is to improve the encoder during training.

---

## 20. Confidence head

The confidence head predicts a single reliability value for the entire sequence.

The model selects the first encoder state:

```math
H_{\text{enc}}[:,0]\in\mathbb{R}^{B\times208}
```

and applies a linear layer:

```math
[B,208]\rightarrow[B,1].
```

After sigmoid:

```math
\operatorname{confidence}\in[0,1]^{B\times1}.
```

There is no dedicated CLS token. The first real frame acts as a summary position. Repeated self-attention and convolution allow information from the rest of the sequence to reach it.

The confidence value is not exactly the probability that the entire phrase is correct. Its supervision is based on the recognition quality achieved by an earlier model, so it is better interpreted as predicted expected reliability.

---

## 21. Two-round training and confidence targets

Training is performed in two rounds.

### 21.1 Round 1: smaller out-of-fold model

The first model uses:

- hidden dimension 144;
- six encoder blocks;
- four attention heads;
- one all-landmark feature extractor;
- one forward decoder;
- Transformer-XL-style relative positional attention.

It is trained in four folds. For each fold, the model predicts examples that were excluded from its training data. These are out-of-fold, or OOF, predictions.

### 21.2 Per-example recognition score

Every OOF prediction is compared with its ground-truth phrase using normalized Damerau-Levenshtein similarity:

```math
s_i
=
\frac{|y_i|-D(y_i,\hat{y}_i)}{|y_i|}.
```

Here:

- `|yᵢ|` is the ground-truth phrase length;
- `D` is Damerau-Levenshtein edit distance;
- `ŷᵢ` is the OOF prediction.

If multiple round-one seeds exist for a fold, their per-example scores are averaged. The final scores are clipped into `[0,1]` when loaded by the second-round dataset.

Supplemental examples are assigned the neutral target `0.5` because they do not have equivalent OOF predictions.

### 21.3 Round 2: final model

The final 208-dimensional, 14-block model is trained using those scores as confidence targets. This lets it learn which landmark sequences resemble examples that earlier recognizers found reliable or unreliable.

---

## 22. Training losses

### 22.1 Forward character loss

The forward logits and normal labels produce cross-entropy:

```math
L_{\text{fwd}}
=
\operatorname{CE}(Z_{\text{fwd}},Y).
```

### 22.2 Backward character loss

The backward logits and reversed labels produce:

```math
L_{\text{bwd}}
=
\operatorname{CE}(Z_{\text{bwd}},Y_{\text{reversed}}).
```

### 22.3 Confidence loss

The confidence logit and soft OOF score produce binary cross-entropy with logits:

```math
L_{\text{conf}}
=
\operatorname{BCEWithLogits}(z_{\text{conf}},s).
```

Although BCE is often described using binary targets, it also supports soft targets such as `0.3` or `0.8`.

### 22.4 Combined objective

The complete final loss is:

```math
L
=
0.98
\left(
0.6L_{\text{fwd}}
+
0.4L_{\text{bwd}}
\right)
+
0.02L_{\text{conf}}.
```

Recognition remains the dominant objective. The backward direction contributes substantial auxiliary pressure, while the confidence head receives only 2% of the total weight.

---

## 23. Data augmentation

Augmentation is a major part of this solution because landmark extraction is noisy and signing varies widely between people.

The final pipeline is configured in `configs/cfg_2.py` and implemented in `configs/augmentations.py`.

### 23.1 Global temporal resampling

The complete sequence is resampled between roughly `0.3×` and `2×` its original speed. The output phrase does not change.

This teaches the model that signing speed is not part of character identity.

### 23.2 Dynamic resampling

The sequence is divided into many chunks, and each chunk receives a slightly different rate between approximately `0.9×` and `1.1×`.

This simulates natural acceleration and deceleration rather than applying one uniform speed change to the whole phrase.

### 23.3 Time shift

A positive shift prepends zero frames. A negative shift removes frames from the beginning.

This makes the model robust to recording boundaries and the exact time at which signing begins.

### 23.4 Spatial affine transformation

The `x-y` coordinates receive random:

- scale;
- shear;
- translation;
- rotation up to approximately ±30 degrees.

The `z` coordinate is separated and reattached unchanged. This simulates changes in camera framing, signer position, and modest viewpoint variation.

### 23.5 Horizontal flip

The code negates the `x` coordinate and reorders landmarks using an anatomical symmetry table. A correct flip must swap corresponding left and right landmarks; changing the coordinate sign alone would produce anatomically inconsistent data.

This augmentation improves robustness to left-handed and right-handed signing.

### 23.6 Finger dropout

Random finger landmark groups are erased during selected temporal windows. A finger group contains four non-wrist landmarks.

This directly simulates one of the most common MediaPipe failures: individual fingers disappearing due to occlusion, fast motion, or poor detection.

### 23.7 Face, pose, and hand dropout

The pipeline can remove face, pose, or hand landmark groups. This prevents the network from becoming completely dependent on one region and encourages redundancy across the global and part representations.

### 23.8 Temporal masking

Continuous frame ranges are set to zero. Different variants hide:

- one relatively long region;
- two medium regions;
- four shorter regions.

The model must reconstruct the phrase even when parts of the temporal evidence are missing.

### 23.9 Spatial masking

The configured `SpatialMask` intends to remove landmarks lying within a random rectangle of coordinate space. However, the implementation calculates a masked tensor and then returns the original input. As written, this particular configured augmentation is a no-op. This is an implementation detail, not an intended architectural principle.

### 23.10 Outer CutMix

Outer CutMix combines two examples from the same participant. It selects a fractional cut point for their landmark sequences and corresponding phrase strings, then joins complementary portions.

Conceptually:

```text
motion suffix from example A + motion prefix from example B
                         ↕
phrase suffix from A       + phrase prefix from B
```

Keeping the participant fixed reduces abrupt signer-specific differences. The confidence scores are also mixed according to the cut ratio.

This augmentation creates new sequence-to-sequence examples rather than mixing image pixels or class probabilities in the conventional CutMix fashion.

### 23.11 Decoder-input masking

This is a target-side augmentation rather than a landmark augmentation. Twenty percent of previous-character inputs are replaced by a mask token while the correct next-character targets remain unchanged.

It teaches the decoder to recover from incomplete or incorrect output history.

---

## 24. Supplemental-data sampling

The final dataset contains original and supplemental examples.

- Original examples are represented individually.
- Supplemental examples are grouped by phrase.
- During training, one supplemental recording is sampled per unique phrase.

This reduces the influence of repeated supplemental phrases and prevents them from dominating the training distribution simply because many recordings share the same text.

Validation excludes supplemental examples and evaluates only the original competition distribution.

---

## 25. Optimization recipe

The final configuration uses:

- AdamW;
- initial configured learning rate `0.0045`;
- weight decay `0.08`;
- cosine learning-rate decay;
- a ten-epoch warm-up period;
- 400 epochs;
- batch size 64;
- gradient accumulation over eight batches;
- gradient clipping at norm 4;
- mixed-precision training.

### 25.1 Gradient accumulation

The loss is divided by eight and gradients are accumulated before each optimizer update. With a batch size of 64, this simulates an effective batch of approximately:

```math
64\times8=512
```

examples per optimizer step in this script.

### 25.2 Gradient clipping

Before an optimizer update, the global gradient norm is limited to 4. This reduces the risk that a rare unstable batch causes an excessively large parameter update.

### 25.3 Mixed precision

Many operations use lower-precision floating-point arithmetic to reduce GPU memory usage and improve throughput. Numerically sensitive operations, such as the encoder attention softmax, are explicitly computed in float32 where appropriate.

---

## 26. Autoregressive inference

Inference begins with only the BOS token:

```math
[B,1].
```

The decoder produces vocabulary logits for the current position:

```math
[B,1,63].
```

The highest-logit token is selected with `argmax` and appended. At generation step `k`, the conceptual decoder input is:

```math
[B,k].
```

and only the final output position is used to choose the next token.

The loop stops when EOS is generated or the maximum phrase length is reached.

The model uses greedy decoding rather than beam search. Greedy decoding is cheaper and simpler for TFLite deployment, though it does not search multiple competing phrase hypotheses.

---

## 27. Confidence-based post-processing

The competition metric is based on total normalized Damerau-Levenshtein edit distance:

```math
\operatorname{score}
=
\frac{\sum_i |y_i|-\sum_iD(y_i,\hat y_i)}
{\sum_i|y_i|}.
```

An arbitrary long prediction for a corrupted sample can create substantial edit-distance damage. The final system therefore uses a fallback rule.

If either condition is true:

```math
\operatorname{confidence}<0.15
```

or:

```math
T<15,
```

the generated phrase is replaced with the fixed dummy phrase:

```text
2 a-e -aroe
```

This is a metric-oriented fallback. It is not intended as a meaningful recognition of the sample; it limits expected edit-distance damage on examples considered unrecoverable.

---

## 28. Two-model ensemble

The final submitted artifact contains two independently trained round-two models. Both are full-fit models trained with `fold = -1`, and random seeds are generated because the configured seed is negative.

The two models do not average their encoder states. Each performs its own complete pipeline:

```text
feature extraction → encoder → forward decoder
```

At every generated character step, their logits are averaged:

```math
z_{\text{ensemble}}
=
0.5z_1+0.5z_2.
```

The next token is:

```math
\hat y=\arg\max z_{\text{ensemble}}.
```

Confidence logits are similarly averaged before sigmoid:

```math
c
=
\sigma(0.5c_1+0.5c_2).
```

Logit averaging often reduces seed-specific errors and improves stability at a moderate computational cost.

The `decoder2` name inside the final TensorFlow ensemble refers to the forward decoder of the second independently trained model. It should not be confused with the PyTorch model's training-only backward decoder.

---

## 29. PyTorch-to-TensorFlow conversion and TFLite deployment

Training and development are performed in PyTorch. The competition requires a TensorFlow Lite model, so the architecture is manually reconstructed in TensorFlow.

The conversion script:

1. loads two PyTorch checkpoints;
2. creates matching TensorFlow feature stems, encoders, decoders, and confidence heads;
3. maps PyTorch parameter names to TensorFlow variables;
4. transposes convolution and dense weights where the frameworks use different layouts;
5. validates the transferred submodels;
6. wraps both models in one ensemble module;
7. saves a TensorFlow SavedModel;
8. converts it to TensorFlow Lite with float16 optimization.

### 29.1 Decoder KV cache

During autoregressive generation, self-attention keys and values from previous decoder positions do not change. The deployment decoder stores these tensors in a key-value cache.

Without a cache, step `k` would repeatedly recompute attention projections for all `k` earlier tokens. With the cache, only the new token needs to be projected, which makes generation more efficient.

### 29.2 Fixed TFLite loop

The TFLite model executes a fixed maximum number of decoding iterations. Once EOS has appeared, later iterations are forced toward PAD behavior, and the output is truncated at the first EOS afterward.

### 29.3 Float16 optimization

The converter allows model weights and supported operations to use 16-bit floating-point representation. This reduces artifact size and can improve device efficiency while retaining much more range than integer quantization.

---

## 30. Complete component input/output reference

| Component | Input | Output |
|---|---|---|
| Raw preprocessed file | `[T, 390]` | `[T, 390]` |
| Reshape | `[B, T, 390]` | `[B, T, 130, 3]` |
| Global normalization | `[B, T, 130, 3]` | `[B, T, 130, 3]` |
| Resize/pad | `[B, T, 130, 3]` | `[B, 384, 130, 3]` and mask `[B, 384]` |
| Part selection | `[B, 384, 130, 3]` | four tensors `[B, 384, Lₚ, 3]` |
| Part normalization | `[B, 384, Lₚ, 3]` | `[B, 384, Lₚ, 3]` |
| All Conv2D | `[B, 3, 384, 130]` | `[B, 32, 384, 65]` |
| All stem flatten | `[B, 32, 384, 65]` | `[B, 384, 2080]` |
| All stem FC | `[B, 384, 2080]` | `[B, 384, 208]` |
| One part Conv2D | `[B, 3, 384, Lₚ]` | `[B, 32, 384, ceil(Lₚ/2)]` |
| One part FC | `[B, 384, 32·ceil(Lₚ/2)]` | `[B, 384, 52]` |
| Part concatenation | four × `[B, 384, 52]` | `[B, 384, 208]` |
| Feature addition | two × `[B, 384, 208]` | `[B, 384, 208]` |
| One encoder block | `[B, 384, 208]` | `[B, 384, 208]` |
| Encoder Q/K/V split | `[B, 384, 208]` | `[B, 4, 384, 52]` each |
| Encoder attention scores | Q and K | `[B, 4, 384, 384]` |
| Encoder Conv pointwise 1 | `[B, 208, 384]` | `[B, 416, 384]` |
| Encoder GLU | `[B, 416, 384]` | `[B, 208, 384]` |
| Encoder depthwise Conv1D | `[B, 208, 384]` | `[B, 208, 384]` |
| Final encoder | `[B, 384, 208]` | `[B, 384, 208]` |
| Decoder token embedding | `[B, 33]` | `[B, 33, 208]` |
| Decoder self-attention | `[B, 33, 208]` | `[B, 33, 208]` |
| Decoder cross-attention | decoder `[B, 33, 208]`, encoder `[B, 384, 208]` | `[B, 33, 208]` |
| Decoder FFN | `[B, 33, 208]` | intermediate `[B, 33, 512]`, output `[B, 33, 208]` |
| LM head | `[B, 33, 208]` | `[B, 33, 63]` |
| Confidence head | encoder first state `[B, 208]` | logit `[B, 1]` |
| Backward decoder | reversed encoder and reversed labels | `[B, 33, 63]` |
| Each loss | logits and labels/score | scalar |
| Greedy step | prefix `[B, k]` and encoder memory | next-token logits `[B, 63]` |
| Final decoder output | encoder memory | up to 33 generated token IDs |

---

## 31. Design choices summarized

### Why use landmarks instead of raw video?

Landmarks remove most appearance information and greatly reduce input size. The model can focus on geometry and motion rather than learning low-level visual detection from pixels. This makes on-device deployment much more practical, though it also makes the recognizer dependent on MediaPipe quality.

### Why use both global and part-normalized inputs?

Global coordinates preserve relationships between body regions. Part normalization emphasizes local shape and reduces sensitivity to translation and scale. Their fusion provides both invariance and context.

### Why use Conv2D before the Transformer?

Conv2D gives the model a cheap local inductive bias over short temporal windows and neighboring landmark indices. It reduces the landmark-axis size and converts coordinates into a more useful frame embedding before expensive global attention begins.

### Why preserve one token per frame?

Character timing varies, and hard pooling could remove brief but important transitions. Preserving frame resolution lets the decoder learn a soft character-to-frame alignment.

### Why combine attention and temporal convolution?

Attention is excellent for global relationships but does not inherently prefer local smooth motion. Convolution efficiently models nearby temporal structure. The two mechanisms complement each other.

### Why use RoPE?

RoPE provides relative temporal-position information inside attention without adding a large learned position table. It also ports cleanly to the custom TensorFlow implementation.

### Why use a small feed-forward expansion?

An expansion factor of one reduces computation and parameters. The saved capacity is spent on 14 hybrid attention-convolution blocks while keeping the model deployable.

### Why use an autoregressive decoder instead of frame classification?

There is no one-to-one mapping between frames and characters. The autoregressive decoder learns soft alignment, variable output length, and character-level context jointly.

### Why use a backward decoder?

It supplies bidirectional sequence supervision to the shared encoder without increasing inference cost.

### Why use a confidence head?

Some sequences are too short or corrupted for reliable recognition. Predicting expected recognition quality allows the system to replace catastrophic outputs with a safer fallback.

### Why use two seeds at inference?

Independently trained models make different errors. Averaging their logits reduces variance and generally improves robustness.

---

## 32. Important implementation caveats

These details describe the code as written and are useful when reproducing or modifying the project.

### 32.1 No pretrained ASR or LLaMA weights

`Speech2TextConfig.from_pretrained(...)` loads a configuration, not a pretrained decoder checkpoint. The LLaMA code supplies the attention and RoPE implementation, not pretrained language-model weights. The network learns ASL recognition from scratch.

### 32.2 Not the complete original Squeezeformer

The repository keeps the hybrid attention-convolution block idea but removes the original temporal U-Net, sequence-length reduction, and recovery stages. Some class docstrings still mention subsampling even though it is not performed.

### 32.3 Encoder attention dropout configuration is unused

The custom final LLaMA-style encoder attention does not apply the configured attention dropout. The decoder attention does use its own configured dropout.

### 32.4 Encoder input dropout is unused

The encoder configuration contains an input-dropout value, but the final `SqueezeformerEncoder` does not apply an input-dropout layer.

### 32.5 PAD positions contribute to character loss

The cross-entropy ignore index is `-100`, but target padding is represented by token ID 59 and is not converted to `-100`. Therefore PAD positions after EOS contribute to the loss as written. The model is explicitly trained to predict PAD at those target locations even though generation stops at EOS.

### 32.6 SpatialMask is a no-op

The transform calculates a masked tensor called `x_new` but returns the original `data`. Other augmentations remain active.

### 32.7 PyTorch and TensorFlow resizing differ

The PyTorch `F.interpolate` calls use their default interpolation mode in several places, while the TensorFlow deployment path explicitly uses bilinear image resizing for long sequences. This creates a small preprocessing mismatch, primarily for inputs longer than 384 frames.

### 32.8 Confidence uses the first frame, not a CLS token

There is no appended summary token. The design assumes encoder mixing makes the first valid frame sufficiently global for sample-level confidence prediction.

### 32.9 Training-only `decoder2` and deployment `decoder2` differ

Inside one PyTorch final model, `decoder2` is the backward auxiliary decoder. Inside the TensorFlow ensemble wrapper, the second decoder variable represents the forward decoder of the second model seed. The names refer to different concepts.

---

## 33. Compact glossary

- **Activation function** — A nonlinear operation such as SiLU that lets a network learn more than linear combinations.
- **Argmax** — Selects the index of the largest score; used for greedy token selection.
- **Attention head** — One independent attention subspace that can learn a particular type of relationship.
- **Attention mask** — Prevents attention from using padded or future positions.
- **Autoregressive decoding** — Producing one token at a time using previously generated tokens.
- **Backward decoder** — Training-only decoder that reconstructs the phrase in reverse order.
- **Batch** — A group of examples processed together.
- **BatchNorm** — Normalizes activations using statistics collected across examples and positions.
- **BCE** — Binary cross-entropy; here it trains a scalar confidence logit against a soft score.
- **BOS** — Beginning-of-sequence token.
- **Channel** — One feature stream; coordinates are three input channels, and the Conv2D stem produces 32 output channels.
- **Checkpoint** — Saved learned model parameters.
- **Convolution** — A learned local filter reused across positions.
- **Cross-attention** — Attention in which decoder queries read encoder keys and values.
- **Cross-entropy** — Loss that penalizes low logits for the correct character class.
- **Decoder** — Converts encoder memory and previous output tokens into the next output token.
- **Depthwise convolution** — Applies a separate temporal filter to every channel.
- **Dropout** — Randomly removes activations during training to reduce overfitting.
- **Embedding** — A learned vector representation of a frame or token.
- **Encoder** — Converts the entire input frame sequence into context-rich frame representations.
- **Encoder memory** — The sequence of encoder states supplied to decoder cross-attention.
- **Ensemble** — Multiple trained models whose predictions are combined.
- **EOS** — End-of-sequence token.
- **Epoch** — One complete pass through the training dataset.
- **Feature** — A numerical input or learned property used by the model.
- **Feature extractor/stem** — Initial learned component that turns raw landmarks into frame tokens.
- **Feed-forward network** — Per-token nonlinear channel transformation following attention or convolution.
- **Frame** — One instant in the landmark sequence.
- **Fully connected/linear layer** — Computes `y = Wx + b` to mix or project features.
- **GLU** — Gated Linear Unit; uses a sigmoid gate to control feature flow.
- **Gradient** — Direction and magnitude indicating how a parameter should change to reduce loss.
- **Gradient accumulation** — Adds gradients across several batches before updating parameters.
- **Gradient clipping** — Limits very large gradients for stability.
- **Greedy decoding** — Chooses the highest-scoring next token at every step.
- **Hidden dimension** — Length of a learned internal vector; 208 in the final encoder.
- **Hidden state** — Current internal vector representation of a sequence position.
- **Inference** — Running a trained model without updating parameters.
- **Kernel** — Learned local convolutional filter.
- **KV cache** — Stored decoder attention keys and values from previous generation steps.
- **Landmark** — Tracked anatomical point represented by coordinates.
- **LayerNorm** — Normalizes one token across its hidden features.
- **Learning rate** — Controls optimizer update size.
- **Logit** — Unnormalized output score before softmax or sigmoid.
- **Mask token** — Special decoder token indicating a deliberately hidden previous character.
- **MediaPipe** — Landmark-detection system used to convert video frames into hand, face, and pose points.
- **Mixed precision** — Uses lower numerical precision where safe to improve speed and memory usage.
- **Multi-head attention** — Several attention heads run in parallel and then recombined.
- **Normalization** — Shifts and scales data to a more consistent distribution.
- **OOF prediction** — Prediction for an example made by a model that did not train on that example.
- **Optimizer** — Algorithm such as AdamW that updates model parameters from gradients.
- **PAD** — Padding token used to fill unused target positions.
- **Padding** — Empty frames or tokens appended to equalize sequence lengths.
- **Pointwise convolution** — Kernel-1 convolution that mixes channels independently at each position.
- **Positional encoding** — Gives attention information about sequence order.
- **Post-LayerNorm** — Applies LayerNorm after residual addition.
- **Post-processing** — Rules applied after neural-network prediction.
- **Projection** — Learned transformation from one vector dimension to another.
- **Query, key, value** — Attention representations describing what a position seeks, what each source contains, and what information is retrieved.
- **Residual connection** — Adds a module's input back to its output.
- **RoPE** — Rotary positional encoding applied to attention queries and keys.
- **Self-attention** — Allows positions within the same sequence to exchange information.
- **Sequence** — Ordered list of frames or output tokens.
- **Sigmoid** — Maps a scalar to the range zero to one.
- **SiLU/Swish** — Smooth activation `x·sigmoid(x)`.
- **Soft target** — Target between zero and one rather than a strict binary label.
- **Softmax** — Converts scores into weights that sum to one.
- **Stride** — Distance a convolutional kernel moves between output positions.
- **Teacher forcing** — Supplies the correct previous token during training.
- **Tensor** — Multidimensional numerical array.
- **TensorFlow Lite** — Compact deployment format for mobile and on-device inference.
- **Token** — One sequence element processed by a Transformer; a frame token in the encoder or character token in the decoder.
- **Transformer** — Architecture built around attention, feed-forward modules, residual connections, and normalization.
- **Vocabulary** — Complete set of possible visible and special output tokens.
- **Weight decay** — Regularization that discourages excessively large parameters.

---

## 34. Repository source map

| Topic | Primary file |
|---|---|
| Final configuration | `configs/cfg_2.py` |
| First-round configuration | `configs/cfg_1.py` |
| Final dataset and preprocessing | `data/ds_2.py` |
| First-round dataset | `data/ds_1.py` |
| Final PyTorch architecture | `models/mdl_2_pt.py` |
| First-round PyTorch architecture | `models/mdl_1_pt.py` |
| TensorFlow encoder components | `models/mdl_2_tf.py` |
| Augmentation implementations | `configs/augmentations.py` |
| Training loop | `train.py` |
| OOF confidence-target generation | `scripts/get_train_folded_oof_supp.py` |
| TensorFlow/TFLite conversion | `scripts/convert_cfg_2_to_tf_lite.py` |
| Cached TensorFlow decoder | `scripts/modeling_tf_speech_to_text2_cache.py` |
| Confidence post-processing | `postprocess/pp_2.py` |
| Competition metric | `metrics/metric_1.py` |

---

## 35. Final mental model

The entire solution can be remembered as four stages.

### Stage 1: construct one useful token per frame

```text
Raw landmarks
    ↓
global coordinates + normalized body-part shapes
    ↓
Conv2D over short time and landmark-index neighborhoods
    ↓
one 208-dimensional token per frame
```

### Stage 2: understand the temporal sequence

```text
Global self-attention
    +
local kernel-51 temporal convolution
    ↓
context-rich representation of every frame
```

### Stage 3: translate frames into characters

```text
Causal character self-attention
    +
cross-attention to encoded frames
    ↓
one character at a time until EOS
```

### Stage 4: improve robustness and deployment quality

```text
Backward training objective
+ confidence supervision
+ landmark-aware augmentation
+ two-seed logit ensemble
+ confidence fallback
    ↓
final TFLite phrase prediction
```

The defining idea is not simply “use a Transformer.” It is to give each mechanism the type of structure it handles best:

- Conv2D for local landmark-and-motion patterns;
- depthwise Conv1D for longer local temporal structure;
- encoder self-attention for global frame relationships;
- decoder self-attention for character-sequence context;
- decoder cross-attention for learned frame-to-character alignment;
- auxiliary objectives and post-processing for reliability.

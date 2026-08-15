# Linear Algebra

## Intuition

Machine learning is, at bottom, arithmetic done on enormous piles of numbers. A single photograph is a few hundred thousand numbers. A single sentence, after it has been converted into a form a computer can work with, is a few thousand numbers. A dataset of a million users, each described by two hundred facts, is two hundred million numbers. If we had to write a separate line of arithmetic for every one of those numbers, nothing would ever get built.

Linear algebra is the language that lets us stop talking about individual numbers and start talking about *whole collections of numbers at once*. Instead of "add the first number of this list to the first number of that list, then the second to the second, then the third to the third, ..." we write $\mathbf{u} + \mathbf{v}$ and mean all of it. Instead of "for each of the 200 facts about this user, multiply it by that fact's importance weight and add up the results," we write $\mathbf{w} \cdot  \mathbf{x}$ and mean all of it.

That compression is not just notational convenience. It is what makes machine learning *fast*. Computers have special hardware — the vector units in a CPU, and entire GPUs — designed to perform one operation on thousands of numbers simultaneously. Linear algebra is the interface to that hardware. When you write a matrix multiplication, a GPU can chew through billions of multiply-and-add operations per second. When you write the same computation as a Python `for` loop, it crawls. Every large model that exists today exists because its core computation could be expressed as linear algebra.

There is a second, deeper reason linear algebra matters here. Besides being bookkeeping for lists of numbers, it has a *geometric* meaning. A list of numbers can be pictured as an arrow in space. An operation on those lists can be pictured as a stretching, rotating, or squashing of space itself. That geometric picture is what makes concepts like "distance between two data points," "direction of steepest improvement," "the two features that carry most of the information," and "how similar are these two documents" into precise, computable things. Throughout this book, when we say two things are *similar*, or a model *projects* data into a smaller space, or a direction *matters more* than another, we are speaking the geometric language of linear algebra.

This chapter assumes you have never seen any of this before. Every symbol is defined the first time it is used. Nothing is skipped.

## The Math

### Scalars, Vectors, Matrices, and Tensors

The four objects below are the entire cast of characters. They differ only in how many *indices* you need to point at a single number inside them.

**A scalar** is a single number. That is all. Examples: `5`, $-2.7$, `0`. We write scalars with lowercase italic letters: *a*, *b*, *x*, *λ*. You need zero indices to specify a scalar — it is already just one number.

**A vector** is an ordered list of numbers. We write vectors with lowercase bold letters: **v**, **x**, **w**. We write the list itself inside square brackets:


$$
\mathbf{v} = [3, 1, 4]
$$


The individual numbers in a vector are called its **components** or **entries**. The number of components is the vector's **dimension**. The vector above is 3-dimensional. To refer to a single component we write the vector's letter with a subscript — a small number written below and to the right — starting the count at 1:


$$
v_1 = 3     v_2 = 1     v_3 = 4
$$


You need one index to specify a number inside a vector. When we say "$\mathbf{v} \in \mathbb{R}^n$" (read: "*v* is in R-n"), we mean **v** is a vector of *n* real numbers. $\mathbb{R}$ stands for the real numbers — every ordinary number, including fractions and decimals, positive and negative. So $\mathbf{v} = [3, 1, 4] \in \mathbb{R}^3$.

There is a geometric picture that goes with this. A 2-dimensional vector `[3, 1]` can be drawn as an arrow starting at the origin (the point `(0,0)`) and ending at the point 3 units right and 1 unit up. A 3-dimensional vector is an arrow in 3D space. A 200-dimensional vector is an arrow in a 200-dimensional space that no one can visualize — but every rule we derive in 2D keeps working there, unchanged, and that is exactly why the algebra is worth having.

In machine learning, a vector is usually one of two things: a single **data point** (one user, one image, one sentence, with each component being one measured feature) or a set of **parameters** (the numbers a model learns, with each component being the importance assigned to one feature).

**A matrix** is a rectangular grid of numbers, arranged in rows and columns. We write matrices with uppercase bold letters: **A**, **X**, **W**. Here is a matrix with 2 rows and 3 columns:


$$
\mathbf{A} = [ 1  2  3 ]
    [ 4  5  6 ]
$$


We say **A** is a "2 by 3" matrix, written 2×3 — **rows first, then columns, always**. Getting this order right matters; almost every shape bug in ML code comes from mixing it up. To refer to a single number inside a matrix we use two subscripts, row then column:


$$
A_{11} = 1    A_{12} = 2    A_{13} = 3
A_{21} = 4    A_{22} = 5    A_{23} = 6
$$


You need two indices to specify a number inside a matrix. In machine learning, the single most common use of a matrix is a **dataset**: each row is one data point, each column is one feature. A dataset of 1000 users described by 50 features each is a 1000×50 matrix.

**A tensor** is the general version of this idea: an array of numbers with any number of indices. A scalar is a 0-index tensor, a vector is a 1-index tensor, a matrix is a 2-index tensor, and beyond that we just say "3-dimensional tensor," "4-dimensional tensor," and so on. The number of indices is called the tensor's **rank** or **order**. A color image is naturally a 3-dimensional tensor: height × width × color-channel (red, green, blue). A batch of 32 such images is a 4-dimensional tensor: 32 × height × width × 3. When you reach Part 5 and work with convolutional networks, you will handle 4-dimensional tensors constantly; the name is intimidating but the object is just "a grid of numbers with more than two directions to it."

One more piece of notation, used everywhere from here on. The **transpose** of a matrix flips it across its diagonal, turning rows into columns. It is written with a superscript $T$:


$$
\mathbf{A} = [ 1  2  3 ]        \mathbf{A}^T = [ 1  4 ]
    [ 4  5  6 ]              [ 2  5 ]
                             [ 3  6 ]
$$


A 2×3 matrix transposes into a 3×2 matrix. Transposing a vector turns a column of numbers into a row of numbers, which is why you will often see a dot product written as $\mathbf{x}^\mathbf{T} \mathbf{y}$.

### Summation Notation

Before the operations, one symbol that appears in every formula in this book. The Greek capital sigma, $\sum $, means "add up a sequence of things." The full form looks like this:


$$
\sum _{i=1}^{n} v_i
$$


Read it left to right: "sum, of the quantity *$v_i$*, as *i* runs from 1 up to *n*." The $i=1$ underneath says where the counter starts. The `n` on top says where it stops. The $v_i$ on the right says what to add. It is exactly a `for` loop that accumulates a total:

```python
total = 0
for i in range(1, n + 1):
    total = total + v[i]
```

Concretely, if $\mathbf{v} = [3, 1, 4]$ then *n* = 3 and:


$$
\sum _{i=1}^{3} v_i = v_1 + v_2 + v_3 = 3 + 1 + 4 = 8
$$


That is the entire meaning of the symbol. Whenever you see a $\sum $ in this book, mentally expand it into the loop and the concrete addition, exactly as above.

### Vector Addition

Two vectors of *the same dimension* are added by adding matching components. Vectors of different dimensions cannot be added at all — there is no meaningful pairing of the entries.

**The formula.** For **u** and **v** both in R^n, their sum **w** = **u** + **v** is the vector in R^n whose *i*-th component is:


$$
w_i = u_i + v_i\quad \text{for} \quad i = 1, 2, \dots, n
$$


**Derivation, step by step.** There is nothing to derive here — this is a *definition*, chosen because it matches the geometry. But it is worth seeing why that definition is the natural one.

**Step 1:** Picture **u** = `[3, 1]` as an arrow from the origin going 3 right and 1 up. "Going 3 right and 1 up" is a *displacement* — a set of instructions for moving.

**Step 2:** Picture **v** = `[1, 2]` as a second set of instructions: go 1 right and 2 up.

**Step 3:** Ask what happens if you follow the first set of instructions and then, from wherever you land, follow the second. Horizontally you moved 3, then 1 more, for a total of 3 + 1 = 4. Vertically you moved 1, then 2 more, for a total of 1 + 2 = 3.

**Step 4:** So the combined journey is "4 right and 3 up," which is the vector `[4, 3]`. Component-wise addition falls out of the geometry: each direction's total is just the sum of that direction's parts, because moving right does not affect how far up you are.

**Worked numeric example.** Let **u** = `[3, 1]` and **v** = `[1, 2]`.

**Step 1:** Check the dimensions match. **u** has 2 components, **v** has 2 components. They match, so addition is defined.

**Step 2:** Add the first components: $u_1 + v_1 = 3 + 1 = 4$.

**Step 3:** Add the second components: $u_2 + v_2 = 1 + 2 = 3$.

**Step 4:** Assemble the results in order: **u** + **v** = `[4, 3]`.

Geometrically, this is the "tip-to-tail" rule: slide **v**'s tail to **u**'s tip, and the sum is the arrow from the origin to where you end up. This is drawn in the Diagrams section below.

**Subtraction** works identically with minus signs: $\mathbf{u} - \mathbf{v} = [3 - 1, 1 - 2] = [2, -1]$. The difference **u** − **v** is the arrow that points *from* **v**'s tip *to* **u**'s tip, which is why difference vectors are how we measure "how far apart are these two data points."

### Scalar Multiplication

Multiplying a vector by a single number multiplies every component by that number.

**The formula.** For a scalar *c* and a vector **v** in R^n, the product *c* **v** is the vector whose *i*-th component is:


$$
(c \mathbf{v})_i = c \cdot  v_i\quad \text{for} \quad i = 1, 2, \dots, n
$$


**Derivation, step by step.**

**Step 1:** Ask what "2 **v**" should mean. The most natural reading is **v** + **v** — do the journey twice.

**Step 2:** By the addition rule just established, **v** + **v** has *i*-th component $v_i + v_i$, which is $2 \cdot  v_i$.

**Step 3:** So doubling a vector doubles every component. Extending the same logic to any multiplier (including fractions and negatives) gives the general rule: multiply every component by *c*.

**Step 4:** Note what this does geometrically: the arrow's *direction* is unchanged when *c* > 0, and only its *length* changes, scaled by a factor of *c*. When *c* is negative the arrow flips to point the opposite way. When *c* = 0 the vector collapses to the origin. This is why *c* is called a "scale factor," and why these numbers are called *scalars* — they scale things.

**Worked numeric example.** Let *c* = 2.5 and **v** = $[4, -2, 6]$.

**Step 1:** Multiply the first component: $2.5 \times  4 = 10$.

**Step 2:** Multiply the second component: $2.5 \times  (-2) = -5$.

**Step 3:** Multiply the third component: $2.5 \times  6 = 15$.

**Step 4:** Assemble: $2.5 \cdot  [4, -2, 6] = [10, -5, 15]$.

This single operation is the heart of model training. In Part 1's optimization chapter you will see the update rule $\mathbf{w} ← \mathbf{w} - \alpha  \nabla \mathbf{L}$, which is exactly "scale a vector by a small number, then subtract it." Every training step any model ever takes is a scalar multiplication followed by a vector subtraction.

### The Dot Product

The dot product is the most important operation in this chapter. It takes two vectors of the same dimension and returns a *single number* — a scalar, not a vector.

**The formula.** For **u** and **v** both in R^n:


$$
\mathbf{u} \cdot  \mathbf{v} = \sum _{i=1}^{n} u_i v_i = u_1 v_1 + u_2 v_2 + \dots + u_n v_n
$$


It is also written $\mathbf{u}^\mathbf{T} \mathbf{v}$ (u-transpose-v), which is the same thing written in matrix notation — you will see both.

**Derivation, step by step.** Where does this multiply-and-add pattern come from, and why is it useful?

**Step 1:** Suppose you are scoring a job applicant. You have measured *n* things about them (years of experience, test score, and so on); those measurements are the vector **x**. You have decided how much each measurement matters; those importances are the vector **w**.

**Step 2:** The contribution of measurement *i* to the final score should be "how much of it there is" times "how much it matters": $w_i x_i$.

**Step 3:** The total score is the sum of all the contributions: $w_1 x_1 + w_2 x_2 + ... + w_n x_n$.

**Step 4:** That sum, written compactly with the sigma notation from earlier, is $\sum _{i=1}^{n} w_i x_i$, which is exactly the dot product **w** · **x**. So the dot product is precisely "weighted total." Every linear model, every neuron in every neural network, computes a dot product and nothing more (plus one added constant, and then a nonlinear squashing in the neural network case).

**Step 5:** There is a second, geometric meaning that will matter later. The dot product also satisfies $\mathbf{u} \cdot  \mathbf{v} = ||\mathbf{u}|| ||\mathbf{v}|| cos \theta $, where $\|\mathbf{u}\|$ is the length of **u** (defined below under norms) and *θ* is the angle between the two arrows. The consequence you need: if the two vectors point in similar directions, cos *θ* is near 1 and the dot product is large and positive; if they are perpendicular, cos *θ* = 0 and the dot product is exactly 0; if they point in opposite directions, the dot product is large and negative. This is why the dot product is the standard measure of *similarity* between two data points in ML.

**Worked numeric example.** Let **a** = $[2, -1, 3]$ and **b** = `[4, 0, 5]`.

**Step 1:** Check dimensions. Both have 3 components. Defined.

**Step 2:** Multiply the first components: $a_1 \mathbf{b}_1 = 2 \times  4 = 8$.

**Step 3:** Multiply the second components: $a_2 \mathbf{b}_2 = (-1) \times  0 = 0$.

**Step 4:** Multiply the third components: $a_3 b_3 = 3 \times  5 = 15$.

**Step 5:** Add the three products: $8 + 0 + 15 = 23$.

So **a** · **b** = 23. Note the answer is a plain number, not a vector — the dot product always collapses two lists into one scalar.

**A second worked example, showing perpendicularity.** Let **p** = `[1, 2]` and **q** = $[-2, 1]$.

**Step 1:** $p_1 q_1 = 1 \times  (-2) = -2$.

**Step 2:** $p_2 q_2 = 2 \times  1 = 2$.

**Step 3:** Sum: $-2 + 2 = 0$.

A dot product of exactly 0 means the two arrows meet at a right angle. Sketch them and you will see it: `[1, 2]` goes right-and-up steeply; $[-2, 1]$ goes left-and-up shallowly, exactly 90° away.

### Matrix Multiplication

Matrix multiplication looks intimidating and is really just "a grid of dot products."

**The shape rule.** You can multiply **A** by **B** only when the number of *columns* of **A** equals the number of *rows* of **B**. If **A** is *m*×*n* and **B** is *n*×*p*, then the product **C** = **AB** is *m*×*p*. The two inner numbers must match, and they vanish; the two outer numbers survive as the answer's shape:


$$
(m \times \underbrace{n) \cdot (n}_{\text{these must be equal}} \times p) \rightarrow (m \times p)
$$


**The formula.** The entry in row *i*, column *j* of **C** is the dot product of row *i* of **A** with column *j* of **B**:


$$
C_{ij} = \sum _{k=1}^{n} A_{ik} B_{kj}
$$


**Derivation, step by step.** Why this rule and not, say, multiplying matching entries?

**Step 1:** A matrix's real job is to represent a *transformation*: feed it a vector, get a new vector out. The product **Ax** is defined so that its *i*-th entry is the dot product of row *i* of **A** with **x** — that is, each row of **A** is one "weighted total" recipe applied to the input.

**Step 2:** Now suppose you want to apply transformation **B** first, then transformation **A**. Starting from a vector **x**, you compute **Bx**, then feed that into **A** to get **A**(**Bx**).

**Step 3:** It would be very useful to have a single matrix **C** that does both at once, so that **Cx** = **A**(**Bx**) for every **x**. Working out what **C**'s entries must be to make that true gives exactly $C_{ij} = \sum _k A_{ik} B_{kj}$.

**Step 4:** So matrix multiplication is defined the way it is because it means *function composition* — "do B, then do A." That is also why it is not commutative: **AB** and **BA** are generally different matrices, because doing B-then-A is generally not the same as doing A-then-B (put on socks then shoes; try the reverse).

**Worked numeric example: a 2×3 times a 3×2.** Let


$$
\mathbf{A} = [ 1  2  3 ]        \mathbf{B} = [  7   8 ]
    [ 4  5  6 ]            [  9  10 ]
                           [ 11  12 ]
$$


**Step 1: Check the shapes.** **A** is 2×3, **B** is 3×2. The inner numbers are 3 and 3 — they match, so the product exists. The result **C** will be 2×2 (the outer numbers). So we need to compute exactly four entries.

**Step 2: Compute C_11** — row 1 of **A** dotted with column 1 of **B**. Row 1 of **A** is `[1, 2, 3]`. Column 1 of **B** is `[7, 9, 11]`.


$$
C_{11} = 1\times 7 + 2\times 9 + 3\times 11 = 7 + 18 + 33 = 58
$$


**Step 3: Compute C_12** — row 1 of **A** dotted with column 2 of **B**. Column 2 of **B** is `[8, 10, 12]`.


$$
C_{12} = 1\times 8 + 2\times 10 + 3\times 12 = 8 + 20 + 36 = 64
$$


**Step 4: Compute C_21** — row 2 of **A**, which is `[4, 5, 6]`, dotted with column 1 of **B**, which is `[7, 9, 11]`.


$$
C_{21} = 4\times 7 + 5\times 9 + 6\times 11 = 28 + 45 + 66 = 139
$$


**Step 5: Compute C_22** — row 2 of **A** dotted with column 2 of **B**.


$$
C_{22} = 4\times 8 + 5\times 10 + 6\times 12 = 32 + 50 + 72 = 154
$$


**Step 6: Assemble the 2×2 result** by placing each entry in its row and column:


$$
\mathbf{C} = AB = [  58   64 ]
         [ 139  154 ]
$$


Notice what happened to the shapes: the shared dimension 3 disappeared into the sums, and the surviving 2 and 2 became the answer's shape. When you later see an error message like `shapes (32,784) and (128,10) not aligned`, this rule is what was violated: 784 ≠ 128.

**Why this is the central operation in ML.** Suppose **X** is a dataset with 1000 rows (data points) and 50 columns (features), and **W** is a 50×10 matrix of learned weights that scores each data point on 10 categories. Then **XW** is a single 1000×10 matrix holding *every* score for *every* data point — 500,000 multiply-adds expressed in two characters, and dispatched to hardware built to do exactly this. A neural network layer is precisely this operation.

### The Identity Matrix

**The definition.** The **identity matrix** **I**, of size *n*×*n*, has 1s down the main diagonal (top-left to bottom-right) and 0s everywhere else. For *n* = 3:


$$
I = [ 1  0  0 ]
    [ 0  1  0 ]
    [ 0  0  1 ]
$$


It is the matrix equivalent of the number 1: multiplying by it changes nothing. For any *n*×*n* matrix **A**, $AI = IA = \mathbf{A}$.

**Derivation, step by step (why the 1s-on-the-diagonal pattern does nothing).**

**Step 1:** Take the product **AI** and look at entry `(i, j)`. By the multiplication rule it is $\sum _k A_{ik} I_{kj}$.

**Step 2:** Look at the factor $I_{kj}$. By the definition of **I**, this is 0 for every *k* except *k* = *j*, where it is 1.

**Step 3:** So every term in the sum is zero except the single term where *k* = *j*, which contributes $A_{ij} \times  1$.

**Step 4:** Therefore $(AI)_ij = A_{ij}$ for every *i* and *j* — the product is **A** itself, entry for entry.

**Worked numeric example.** Let **A** = `[[3, 5], [2, 7]]` and **I** = `[[1, 0], [0, 1]]`.

**Step 1:** $(AI)_11$ = row 1 of **A** `[3, 5]` dotted with column 1 of **I** `[1, 0]` = $3\times 1 + 5\times 0 = 3$.

**Step 2:** $(AI)_12$ = $[3, 5] \cdot  [0, 1]$ = $3\times 0 + 5\times 1 = 5$.

**Step 3:** $(AI)_21$ = $[2, 7] \cdot  [1, 0]$ = $2\times 1 + 7\times 0 = 2$.

**Step 4:** $(AI)_22$ = $[2, 7] \cdot  [0, 1]$ = $2\times 0 + 7\times 1 = 7$.

**Step 5:** Assembling: $AI = [[3, 5], [2, 7]] = \mathbf{A}$. Unchanged, as promised.

### The Matrix Inverse

**The definition.** The **inverse** of a square matrix **A**, written **A**^(−1), is the matrix that undoes it:


$$
\mathbf{A} \mathbf{A}^{-1} = \mathbf{A}^{-1} \mathbf{A} = I
$$


If **A** is a transformation that stretches and rotates space, **A**^(−1) is the transformation that puts everything back. Not every matrix has one: if **A** squashes space flat (collapsing two different inputs onto the same output), no transformation can un-squash it, and we say **A** is **singular** or **non-invertible**.

**The 2×2 formula.** For


$$
\mathbf{A} = [ a  b ]
    [ c  d ]
$$


the **determinant** is the single number $det(\mathbf{A}) = ad - bc$, and the inverse is


$$
\mathbf{A}^{-1} = (1 / (ad - bc)) \cdot  [  d  -b ]
                           [ -c   a ]
$$


If $ad - bc = 0$ the formula asks you to divide by zero, which is exactly the signal that the matrix is singular and no inverse exists. Intuitively, the determinant measures how much the matrix scales areas; a determinant of 0 means it flattens area to nothing, and flattening cannot be undone.

**Derivation, step by step.** We can obtain the 2×2 formula directly by demanding that the product be **I**.

**Step 1:** Write the unknown inverse as $\mathbf{M} = [[p, q], [r, s]]$ and require $AM = \mathbf{I}$.

**Step 2:** Expand the four entries of **AM** using the multiplication rule:
$(AM)_11 = ap + br$, $(AM)_12 = aq + bs$, $(AM)_21 = cp + dr$, $(AM)_22 = cq + ds$.

**Step 3:** Set them equal to the entries of **I**: $ap + br = 1$, $aq + bs = 0$, $cp + dr = 0$, $cq + ds = 1$.

**Step 4:** Take the first and third equations, which involve only *p* and *r*. Multiply the first by *d* and the third by *b*, then subtract: $d(ap + br) - b(cp + dr) = d\cdot 1 - b\cdot 0$, which simplifies to $adp - bcp = d$, so $p(ad - bc) = d$ and $p = d / (ad - bc)$.

**Step 5:** Substituting back and repeating the same elimination for the other three unknowns gives $q = -b / (ad - bc)$, $r = -c / (ad - bc)$, and $s = a / (ad - bc)$. That is the boxed formula: swap the diagonal entries, negate the off-diagonal entries, and divide everything by the determinant.

**Worked numeric example.** Let


$$
\mathbf{A} = [ 4  7 ]
    [ 2  6 ]
$$


**Step 1: Compute the determinant.** Here $a = 4, b = 7, c = 2, d = 6$, so $det(\mathbf{A}) = ad - bc = (4)(6) - (7)(2) = 24 - 14 = 10$. It is nonzero, so an inverse exists.

**Step 2: Swap the diagonal entries** *a* and *d*: the 4 and the 6 trade places, giving the top-left 6 and the bottom-right 4.

**Step 3: Negate the off-diagonal entries** *b* and *c*: 7 becomes −7, and 2 becomes −2. The intermediate matrix is $[[6, -7], [-2, 4]]$.

**Step 4: Divide every entry by the determinant, 10:**


$$
\mathbf{A}^{-1} = [  0.6  -0.7 ]
         [ -0.2   0.4 ]
$$


**Step 5: Verify by multiplying $\mathbf{A} \mathbf{A}^{-1}$ and checking we get I.**
- Entry (1,1): $4(0.6) + 7(-0.2) = 2.4 - 1.4 = 1$ ✓
- Entry (1,2): $4(-0.7) + 7(0.4) = -2.8 + 2.8 = 0$ ✓
- Entry (2,1): $2(0.6) + 6(-0.2) = 1.2 - 1.2 = 0$ ✓
- Entry (2,2): $2(-0.7) + 6(0.4) = -1.4 + 2.4 = 1$ ✓

The product is $[[1, 0], [0, 1]] = \mathbf{I}$, confirming the inverse is correct.

**A singular example, for contrast.** Let $\mathbf{B} = [[2, 4], [1, 2]]$. Then $det(\mathbf{B}) = (2)(2) - (4)(1) = 4 - 4 = 0$. No inverse exists. Look at why: the second row is exactly half the first row, so both rows encode the same direction — the matrix squashes all of 2D space onto a single line, and infinitely many different inputs land on the same output. There is no way to reverse that. In ML this shows up as **collinear features** (e.g., you accidentally included both "height in cm" and "height in inches"), which is why solving linear regression by direct matrix inversion can blow up.

### Norms: Measuring the Size of a Vector

A **norm** is a way to answer "how big is this vector?" with a single non-negative number. Different norms answer it differently, and both of the ones below reappear in Part 3 as ways to penalize a model for having large parameters.

**The L2 norm (Euclidean norm)** is ordinary straight-line length:


$$
\|\mathbf{v}\|_2 = \sqrt ( \sum _{i=1}^{n} v_i^2 ) = \sqrt ( v_1^2 + v_2^2 + \dots + v_n^2 )
$$


**Derivation, step by step.**

**Step 1:** In 2D, a vector $[v_1, v_2]$ is an arrow that goes $v_1$ across and $v_2$ up. Those two legs form a right triangle with the arrow as its hypotenuse.

**Step 2:** The Pythagorean relationship says the hypotenuse's length squared equals the sum of the squares of the legs: $length² = v_1² + v_2²$.

**Step 3:** Taking the square root gives $length = \sqrt (v_1² + v_2²)$.

**Step 4:** In 3D, apply the same idea twice — first to the two horizontal legs, then to that result and the vertical leg — and you get $\sqrt (v_1² + v_2² + v_3²)$. The pattern continues for any number of dimensions, giving the general formula. Note also that $||\mathbf{v}||_2² = \mathbf{v} \cdot  \mathbf{v}$, the dot product of a vector with itself, which is a useful shortcut.

**Worked numeric example.** Let **v** = $[3, -4]$.

**Step 1:** Square each component: $3² = 9$, and $(-4)² = 16$. (Squaring removes the sign — length is never negative.)

**Step 2:** Sum the squares: $9 + 16 = 25$.

**Step 3:** Take the square root: $\sqrt (25) = 5$.

So $||\mathbf{v}||_2 = 5$.

**The L1 norm (Manhattan norm)** adds up the absolute values of the components:


$$
\|\mathbf{v}\|_1 = \sum _{i=1}^{n} |v_i| = |v_1| + |v_2| + \dots + |v_n|
$$


The vertical bars $|\mathbf{x}|$ mean **absolute value**: drop the minus sign if there is one, so $|-4| = 4$ and $|3| = 3$.

**Derivation, step by step.**

**Step 1:** Imagine moving through a city laid out on a grid, where you cannot cut diagonally through buildings — you may only travel along streets, east-west or north-south.

**Step 2:** To get to a point 3 blocks east and 4 blocks north, you must walk 3 blocks in one direction and 4 in the other, in some order.

**Step 3:** The total distance walked is $3 + 4 = 7$, regardless of the order — the direction (east versus west) does not change how far you walked, only the sign of the displacement, so we take absolute values.

**Step 4:** Generalizing to *n* directions gives the sum of absolute values. Hence the nickname "Manhattan distance" or "taxicab distance."

**Worked numeric example, same vector.** Let **v** = $[3, -4]$.

**Step 1:** Absolute value of the first component: $|3| = 3$.

**Step 2:** Absolute value of the second component: $|-4| = 4$.

**Step 3:** Sum: $3 + 4 = 7$.

So $||\mathbf{v}||_1 = 7$, while $||\mathbf{v}||_2 = 5$ for the same vector. The straight-line path (5) is shorter than the grid path (7), which is exactly what you would expect.

**A third worked example in 3D.** Let **u** = $[1, -2, 2]$. Then $||\mathbf{u}||_1 = 1 + 2 + 2 = 5$, and $||\mathbf{u}||_2 = \sqrt (1 + 4 + 4) = \sqrt (9) = 3$.

**Why the difference matters later.** When a model is penalized by the L2 norm of its parameters, the penalty grows *quadratically*, so it pushes large parameters down hard but has almost no pull on parameters already near zero — the result is many small nonzero values. When penalized by the L1 norm, the pull toward zero is constant regardless of how small the parameter already is, so parameters get pushed all the way to exactly zero — the result is **sparsity**, a model that ignores most features entirely. That is the entire difference between Ridge and Lasso regression in Part 3, and it comes from these two formulas.

### Eigenvalues and Eigenvectors

This is the most abstract idea in the chapter and it pays off in Part 3 (principal component analysis) and Part 5 (understanding what makes deep networks hard to train).

**The idea.** A matrix **A** generally does two things to a vector: rotates it to point somewhere new, and stretches or shrinks it. But for *some* special vectors, the rotation part does not happen at all — the output points along exactly the same line as the input, only longer or shorter (possibly flipped). Those special vectors are called **eigenvectors**, and the factor by which each is stretched is its **eigenvalue**. ("Eigen" is German for "own" or "characteristic" — these are the matrix's own characteristic directions.)

**The formula.**


$$
\mathbf{A} \mathbf{v} = \lambda  \mathbf{v}          with \mathbf{v} \neq  0
$$


Here **v** is the eigenvector (a nonzero vector) and *λ* (the Greek letter lambda) is the eigenvalue (a scalar). Read it as: "applying **A** to **v** does the same thing as merely scaling **v** by *λ*."

**Derivation of how to find them, step by step.**

**Step 1:** Start from $\mathbf{A} \mathbf{v} = \lambda  \mathbf{v}$ and move everything to one side: $\mathbf{A} \mathbf{v} - \lambda  \mathbf{v} = 0$, where `0` is the vector of all zeros.

**Step 2:** We would like to factor out **v**, but $\mathbf{A} \mathbf{v} - \lambda  \mathbf{v}$ mixes a matrix times a vector with a scalar times a vector. Fix this by writing $\lambda  \mathbf{v}$ as $\lambda  \mathbf{I} \mathbf{v}$ — legal, since **I** leaves **v** unchanged. Now: $\mathbf{A} \mathbf{v} - \lambda  \mathbf{I} \mathbf{v} = 0$, and factoring gives $(\mathbf{A} - \lambda \mathbf{I}) \mathbf{v} = 0$.

**Step 3:** This says the matrix $(\mathbf{A} - \lambda \mathbf{I})$ sends the *nonzero* vector **v** to the zero vector. A matrix that collapses some nonzero vector to zero is exactly a matrix that squashes space flat — a singular matrix.

**Step 4:** And we already know how to detect singularity: the determinant is zero. So the eigenvalues are precisely the values of *λ* satisfying


$$
\det (\mathbf{A} - \lambda I) = 0
$$


This is called the **characteristic equation**. For a 2×2 matrix it works out to a quadratic equation in *λ*, which you solve with the quadratic formula or by factoring.

**Step 5:** Once each *λ* is known, plug it back into $(\mathbf{A} - \lambda \mathbf{I}) \mathbf{v} = 0$ and solve for **v**. That system will always have infinitely many solutions (if **v** is an eigenvector, so is 2**v**, and −7**v**, and so on), so we pick any convenient representative, usually one scaled to have L2 norm 1.

**Fully worked numeric example on a 2×2 matrix.** Let


$$
\mathbf{A} = [ 2  1 ]
    [ 1  2 ]
$$


**Step 1: Form the matrix A − λI.** Subtracting *λ* times the identity subtracts *λ* from each diagonal entry only:


$$
\mathbf{A} - \lambda I = [ 2-\lambda     1  ]
         [  1   2-\lambda   ]
$$


**Step 2: Write down its determinant** using $det = ad - bc$, with $a = 2-\lambda $, $b = 1$, $c = 1$, $d = 2-\lambda $:


$$
\det (\mathbf{A} - \lambda I) = (2-\lambda )(2-\lambda ) - (1)(1) = (2-\lambda )^2 - 1
$$


**Step 3: Expand the square.** $(2-\lambda )² = 4 - 4\lambda  + \lambda ²$, so the determinant is $\lambda ² - 4\lambda  + 4 - 1 = \lambda ² - 4\lambda  + 3$.

**Step 4: Set it to zero and solve.** We need $\lambda ² - 4\lambda  + 3 = 0$. Look for two numbers that multiply to 3 and add to −4: those are −1 and −3. So it factors as $(\lambda  - 1)(\lambda  - 3) = 0$, giving the two eigenvalues **λ₁ = 3** and **λ₂ = 1**.

**Step 5: Find the eigenvector for λ₁ = 3.** Substitute λ = 3 into $\mathbf{A} - \lambda \mathbf{I}$:


$$
\mathbf{A} - 3I = [ 2-3    1  ] = [ -1   1 ]
         [  1   2-3  ]   [  1  -1 ]
$$


We need $(\mathbf{A} - 3I) \mathbf{v} = 0$, i.e. with $\mathbf{v} = [v_1, v_2]$:
- Row 1: $-v_1 + v_2 = 0$, so $v_2 = v_1$.
- Row 2: $v_1 - v_2 = 0$, so $v_2 = v_1$ — the same condition, as expected (the matrix is singular, so the two rows must be redundant).

Any vector with equal components works. Pick the simplest: **v₁** = `[1, 1]`.

**Step 6: Verify λ₁ and v₁.** Compute `A v₁`:
- First entry: $2(1) + 1(1) = 3$.
- Second entry: $1(1) + 2(1) = 3$.

So $\mathbf{A} v₁ = [3, 3] = 3 \cdot  [1, 1] = 3 v₁$ ✓. The output points in exactly the same direction, three times as long.

**Step 7: Find the eigenvector for λ₂ = 1.** Substitute λ = 1:


$$
\mathbf{A} - 1I = [ 1  1 ]
         [ 1  1 ]
$$


We need $v_1 + v_2 = 0$, so $v_2 = -v_1$. Pick **v₂** = $[1, -1]$.

**Step 8: Verify λ₂ and v₂.** Compute `A v₂`:
- First entry: $2(1) + 1(-1) = 2 - 1 = 1$.
- Second entry: $1(1) + 2(-1) = 1 - 2 = -1$.

So $\mathbf{A} v₂ = [1, -1] = 1 \cdot  [1, -1] = 1 \cdot  v₂$ ✓. This direction is left completely unchanged.

**Reading the result.** This matrix stretches everything along the diagonal direction `[1, 1]` by a factor of 3, and leaves the perpendicular direction $[1, -1]$ alone. A circle of points fed through **A** comes out as an ellipse whose long axis lies along `[1, 1]`. Whenever data has an elongated shape like this, the eigenvector with the largest eigenvalue points along the direction of greatest spread — which is exactly the machinery behind principal component analysis in Part 3.

**A named result, mentioned without proof.** The **spectral theorem** guarantees that any *symmetric* matrix (one equal to its own transpose, as our **A** was, since $A_{12} = A_{21} = 1$) has all-real eigenvalues and eigenvectors that are mutually perpendicular — note that our two eigenvectors satisfy $[1,1] \cdot  [1,-1] = 1 - 1 = 0$, confirming it here. We use that guarantee freely; the proof belongs to a linear algebra course, and a pointer is given in Further Reading.

## Where This Is Used in Machine Learning

**Data representation.** Every dataset you will ever load becomes a matrix **X** of shape (number of samples) × (number of features). Every image becomes a tensor. Every sentence, after the embedding step in Part 6, becomes a matrix of shape (number of tokens) × (embedding dimension). Before any learning happens, linear algebra is how the data even gets into memory in a usable shape.

**Linear and logistic regression (Part 3).** The prediction for a single data point is exactly the dot product $\mathbf{w} \cdot \mathbf{x} + b$. The prediction for the entire dataset at once is the matrix product $\mathbf{X}\mathbf{w} + b$. The closed-form "normal equations" solution to linear regression, $\mathbf{w} = (\mathbf{X}^\mathbf{T} \mathbf{X})^{-1} \mathbf{X}^\mathbf{T} \mathbf{y}$, uses transposes, matrix multiplication, and the matrix inverse — every operation in this chapter, in one line.

**Neural networks (Parts 4-5).** One dense layer computes $activation(XW + b)$. That is a matrix multiplication, a vector addition, and an element-wise function. A 100-layer network is 100 of those, stacked. Nothing else is going on structurally. The reason GPUs are the hardware of ML is that they are matrix multiplication engines.

**Similarity and retrieval (Part 6).** Semantic search, retrieval-augmented generation, and recommendation systems all work by embedding items as vectors and ranking by **cosine similarity**, which is the dot product divided by the two L2 norms: $cos \theta  = (\mathbf{u} \cdot  \mathbf{v}) / (||\mathbf{u}||₂ ||\mathbf{v}||₂)$. The whole retrieval step of a RAG system is one big matrix multiplication followed by a sort.

**Attention in transformers (Part 6).** The core attention formula is $\text{softmax} (\mathbf{Q}\mathbf{K}^\mathbf{T} / \sqrt (d)) \mathbf{V}$ — a matrix multiplication of queries and transposed keys, scaled by a scalar, normalized, and multiplied by values. If you can read a matrix product, you can read the attention equation.

**Regularization (Part 3).** L2 regularization adds $\lambda  ||\mathbf{w}||₂²$ to the loss; L1 regularization adds $\lambda  ||\mathbf{w}||₁$. Those are the two norms from this chapter, used verbatim, and their different geometries are what makes L1 produce sparse models and L2 produce small-but-dense ones.

**Dimensionality reduction (Part 3).** Principal component analysis computes the eigenvectors of the data's covariance matrix and keeps the few with the largest eigenvalues. That is this chapter's eigen-decomposition applied directly.

**Debugging real code.** In practice the most common error you will hit in ML engineering is a shape mismatch. Knowing the $(m\times n)(n\times p) \rightarrow  (m\times p)$ rule cold turns a cryptic stack trace into a five-second fix.

## Diagrams

**Diagram 1: Vector addition as tip-to-tail travel.** This shows how $\mathbf{u} + \mathbf{v} = [4, 3]$ arises by following **u** and then **v**, and why the component-wise rule is the right definition.

```mermaid
flowchart LR
    O["Origin (0,0)"] -->|"u = [3,1]: move 3 right, 1 up"| P["Point (3,1)"]
    P -->|"v = [1,2]: move 1 right, 2 up"| Q["Point (4,3)"]
    O -.->|"u + v = [4,3]: the single arrow with the same endpoint"| Q
    subgraph Arithmetic
      X["x-components: 3 + 1 = 4"]
      Y["y-components: 1 + 2 = 3"]
    end
    Q --- X
    Q --- Y
```

**Diagram 2: A matrix as a linear transformation.** A matrix is a machine that takes a vector in and emits a transformed vector out. The eigenvectors are the special inputs that come out pointing the same way.

```mermaid
flowchart TD
    IN["Input vector x in R^2"] --> M["Matrix A = [[2,1],[1,2]]<br/>row 1 dot x, row 2 dot x"]
    M --> OUT["Output vector Ax in R^2"]
    IN --> CASE{"Does x lie along a<br/>special direction?"}
    CASE -->|"x = [1,1] (eigenvector)"| E1["Ax = [3,3] = 3x<br/>same direction, stretched 3x<br/>eigenvalue = 3"]
    CASE -->|"x = [1,-1] (eigenvector)"| E2["Ax = [1,-1] = 1x<br/>completely unchanged<br/>eigenvalue = 1"]
    CASE -->|"x = [1,0] (generic)"| E3["Ax = [2,1]<br/>direction changed: rotated and stretched"]
```

**Diagram 3: Which later chapters depend on which concept here.** Use this to know what you must be solid on before moving forward.

```mermaid
flowchart LR
    V["Vectors &amp; dot product"] --> LR["Linear / logistic regression<br/>Part 3"]
    V --> NN["Neural network layers<br/>Part 4"]
    V --> SIM["Cosine similarity, embeddings,<br/>retrieval &amp; RAG - Part 6"]
    MM["Matrix multiplication"] --> NN
    MM --> ATT["Transformer attention<br/>Part 6"]
    MM --> LR
    INV["Inverse &amp; determinant"] --> NE["Normal equations for<br/>linear regression - Part 3"]
    NORM["L1 / L2 norms"] --> REG["Ridge &amp; Lasso regularization<br/>Part 3"]
    NORM --> CLIP["Gradient clipping &amp; weight decay<br/>Part 5"]
    EIG["Eigenvalues / eigenvectors"] --> PCA["Principal component analysis<br/>Part 3"]
    EIG --> COND["Why some loss surfaces are<br/>hard to optimize - Part 4"]
    TEN["Tensors"] --> CNN["Convolutional networks<br/>Part 5"]
```

## From-Scratch Implementation

Here every operation is written in pure Python with explicit loops and no libraries at all — not even NumPy. The point is to make visible exactly which numbers get multiplied and added, because after this you will never write these loops again; NumPy will do it for you, and you should know what it is doing.

```python
"""Linear algebra from scratch: pure Python, no imports at all.

Vectors are Python lists of numbers: [1.0, 2.0, 3.0]
Matrices are lists of row-lists:     [[1, 2, 3], [4, 5, 6]]
"""


def vector_add(u, v):
    """Element-wise sum of two vectors of equal length."""
    if len(u) != len(v):
        raise ValueError(f"dimension mismatch: {len(u)} vs {len(v)}")
    result = []
    for i in range(len(u)):
        result.append(u[i] + v[i])
    return result


def scalar_multiply(c, v):
    """Multiply every component of v by the scalar c."""
    result = []
    for i in range(len(v)):
        result.append(c * v[i])
    return result


def dot_product(u, v):
    """Sum over i of u[i] * v[i]. Returns a single number."""
    if len(u) != len(v):
        raise ValueError(f"dimension mismatch: {len(u)} vs {len(v)}")
    total = 0.0
    for i in range(len(u)):          # this loop IS the sigma notation
        total += u[i] * v[i]
    return total


def matrix_multiply(A, B):
    """Multiply an (m x n) matrix by an (n x p) matrix, giving (m x p)."""
    m = len(A)            # rows of A
    n = len(A[0])         # columns of A
    n_check = len(B)      # rows of B
    p = len(B[0])         # columns of B
    if n != n_check:
        raise ValueError(f"cannot multiply ({m}x{n}) by ({n_check}x{p})")

    # Start with an m x p grid of zeros.
    C = [[0.0 for _ in range(p)] for _ in range(m)]

    for i in range(m):            # for each output row
        for j in range(p):        # for each output column
            total = 0.0
            for k in range(n):    # dot product of A's row i and B's column j
                total += A[i][k] * B[k][j]
            C[i][j] = total
    return C


def l2_norm(v):
    """Euclidean length: sqrt(sum of squares). No math module needed."""
    total = 0.0
    for i in range(len(v)):
        total += v[i] * v[i]
    return total ** 0.5      # ** 0.5 is the square root


def l1_norm(v):
    """Manhattan length: sum of absolute values."""
    total = 0.0
    for i in range(len(v)):
        total += abs(v[i])
    return total


def transpose(A):
    """Flip rows and columns: (m x n) becomes (n x m)."""
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def identity(n):
    """The n x n identity matrix: 1s on the diagonal, 0s elsewhere."""
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def determinant_2x2(A):
    """det([[a, b], [c, d]]) = ad - bc."""
    (a, b), (c, d) = A[0], A[1]
    return a * d - b * c


def inverse_2x2(A):
    """Swap the diagonal, negate the off-diagonal, divide by the determinant."""
    det = determinant_2x2(A)
    if det == 0:
        raise ValueError("matrix is singular: no inverse exists")
    (a, b), (c, d) = A[0], A[1]
    return [[d / det, -b / det],
            [-c / det, a / det]]


def eigen_2x2(A):
    """Eigenvalues of a 2x2 matrix, by solving lambda^2 - tr*lambda + det = 0.

    The characteristic equation det(A - lambda*I) = 0 expands, for a 2x2
    matrix, to lambda^2 - (a+d)*lambda + (ad - bc) = 0. Solve it with the
    quadratic formula. Returns (larger, smaller); assumes real roots.
    """
    (a, b), (c, d) = A[0], A[1]
    trace = a + d                      # sum of the diagonal
    det = a * d - b * c
    discriminant = trace * trace - 4 * det
    if discriminant < 0:
        raise ValueError("eigenvalues are complex; not handled here")
    root = discriminant ** 0.5
    return ((trace + root) / 2, (trace - root) / 2)


if __name__ == "__main__":
    u = [3, 1]
    v = [1, 2]
    print("u + v            =", vector_add(u, v))              # [4, 3]
    print("2.5 * [4,-2,6]   =", scalar_multiply(2.5, [4, -2, 6]))  # [10.0, -5.0, 15.0]

    a = [2, -1, 3]
    b = [4, 0, 5]
    print("a . b            =", dot_product(a, b))             # 23.0
    print("[1,2] . [-2,1]   =", dot_product([1, 2], [-2, 1]))  # 0.0 (perpendicular)

    A = [[1, 2, 3],
         [4, 5, 6]]
    B = [[7, 8],
         [9, 10],
         [11, 12]]
    print("A @ B            =", matrix_multiply(A, B))  # [[58, 64], [139, 154]]

    print("A^T              =", transpose(A))           # [[1,4],[2,5],[3,6]]

    M = [[3, 5], [2, 7]]
    print("M @ I            =", matrix_multiply(M, identity(2)))  # unchanged

    P = [[4, 7], [2, 6]]
    P_inv = inverse_2x2(P)
    print("P^-1             =", P_inv)                          # [[0.6,-0.7],[-0.2,0.4]]
    print("P @ P^-1         =", matrix_multiply(P, P_inv))      # identity (up to rounding)

    print("L2 of [3,-4]     =", l2_norm([3, -4]))       # 5.0
    print("L1 of [3,-4]     =", l1_norm([3, -4]))       # 7.0
    print("L2 of [1,-2,2]   =", l2_norm([1, -2, 2]))    # 3.0

    print("eigenvalues of [[2,1],[1,2]] =", eigen_2x2([[2, 1], [1, 2]]))  # (3.0, 1.0)
```

Running this prints the numbers derived by hand earlier in the chapter: `[4, 3]`, `23.0`, `[[58.0, 64.0], [139.0, 154.0]]`, `5.0`, `7.0`, and `(3.0, 1.0)`. The one place the output is not exactly what the algebra predicts is $\mathbf{P} @ \mathbf{P}^-1$, which comes back as $[[0.9999999999999998, 4.44e-16], [-2.22e-16, 1.0000000000000004]]$ rather than a clean identity matrix — that is ordinary floating-point rounding, and it is why real code compares matrices with a tolerance ($abs(a - b) < 1e-9$) rather than with $==$. If you change a matrix and the output surprises you, re-derive it by hand — the loops above are the definition, nothing more.

## Library Implementation

NumPy replaces every loop above with a single expression, and runs it in optimized compiled code rather than in the Python interpreter — typically 10 to 100 times faster on real-sized data.

```python
import numpy as np

# --- Creating arrays -------------------------------------------------------
u = np.array([3, 1])
v = np.array([1, 2])
a = np.array([2, -1, 3])
b = np.array([4, 0, 5])

A = np.array([[1, 2, 3],
              [4, 5, 6]])          # shape (2, 3)
B = np.array([[7, 8],
              [9, 10],
              [11, 12]])           # shape (3, 2)

print(A.shape, B.shape)            # (2, 3) (3, 2)  <- always check shapes first

# --- Vector operations -----------------------------------------------------
print(u + v)                       # [4 3]
print(2.5 * np.array([4, -2, 6]))  # [10.  -5.  15.]
print(np.dot(a, b))                # 23
print(a @ b)                       # 23   (the @ operator is matrix multiply)
print(np.dot([1, 2], [-2, 1]))     # 0    (perpendicular)

# --- Matrix multiplication -------------------------------------------------
C = A @ B                          # preferred modern syntax
print(C)                           # [[ 58  64]
                                   #  [139 154]]
print(C.shape)                     # (2, 2)
print(A.T)                         # transpose -> shape (3, 2)

# NOTE: A * B would be ELEMENT-WISE multiplication, not matrix multiplication.
# This is the single most common NumPy bug in ML code. Use @ for matmul.

# --- Identity, determinant, inverse ----------------------------------------
I = np.eye(2)
M = np.array([[3.0, 5.0], [2.0, 7.0]])
print(M @ I)                       # unchanged: [[3. 5.] [2. 7.]]

P = np.array([[4.0, 7.0], [2.0, 6.0]])
print(np.linalg.det(P))            # 10.000000000000002  (floating-point!)
P_inv = np.linalg.inv(P)
print(P_inv)                       # [[ 0.6 -0.7] [-0.2  0.4]]
print(P @ P_inv)                   # [[1. 0.] [0. 1.]] up to rounding

# In production, prefer np.linalg.solve(P, y) over inv(P) @ y: it is both
# faster and numerically more stable.

# --- Norms -----------------------------------------------------------------
w = np.array([3.0, -4.0])
print(np.linalg.norm(w))           # 5.0   (L2 is the default)
print(np.linalg.norm(w, ord=2))    # 5.0
print(np.linalg.norm(w, ord=1))    # 7.0
print(np.linalg.norm([1.0, -2.0, 2.0]))   # 3.0

# --- Eigenvalues and eigenvectors ------------------------------------------
S = np.array([[2.0, 1.0], [1.0, 2.0]])

# S is SYMMETRIC, so use eigh (the "h" is for Hermitian, the complex-number
# generalization of symmetric). By the spectral theorem above, a symmetric
# matrix has real eigenvalues, and eigh exploits that to return real numbers.
# The general np.linalg.eig makes no such assumption and returns COMPLEX
# dtype -- [3.+0.j, 1.+0.j] -- which is correct but awkward to read and
# less numerically stable here. For symmetric matrices, always reach for eigh.
eigenvalues, eigenvectors = np.linalg.eigh(S)
print(eigenvalues)                 # [1. 3.]   <- eigh sorts ASCENDING
print(eigenvectors)                # columns are the eigenvectors, unit length:
                                   # [[-0.7071  0.7071]
                                   #  [ 0.7071  0.7071]]
# Column 1 is [0.7071, 0.7071], which is [1,1] scaled to length 1
# (1/sqrt(2) = 0.7071), paired with lambda = 3. Column 0 is
# [-0.7071, 0.7071], which is [1,-1] scaled to length 1 and pointing the
# opposite way, paired with lambda = 1 -- an eigenvector times any nonzero
# scalar is still an eigenvector, so this is the same direction we derived.

# Verify the defining equation A v = lambda v for the lambda = 3 pair:
v1 = eigenvectors[:, 1]
print(S @ v1)                      # [2.1213 2.1213]
print(eigenvalues[1] * v1)         # [2.1213 2.1213]  <- identical

# --- Cosine similarity, used constantly in Part 6 --------------------------
def cosine_similarity(x, y):
    return (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))

# Round before printing: [2,2] is exactly 2x [1,1], so the true answer is
# exactly 1.0, but the un-rounded computation returns 0.9999999999999998 --
# the same floating-point rounding seen with P @ P^-1 above.
print(round(cosine_similarity(np.array([1.0, 1.0]), np.array([2.0, 2.0])), 10))  # 1.0
print(round(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 10))  # 0.0
```

Three habits worth forming now. First, print `.shape` before every matrix multiplication until the $(m\times n)(n\times p)$ rule is automatic. Second, remember that $*$ is element-wise and `@` is matrix multiplication; silently getting the wrong one is the classic way to produce a model that trains but never learns. Third — and this is the same point the $\mathbf{P} @ \mathbf{P}^-1$ output made in the previous section — never compare a floating-point result to an exact value with $==$. The cosine similarity of `[1,1]` and `[2,2]` is *mathematically* exactly 1.0, but the divisions and square roots along the way leave `0.9999999999999998`. Round it for display, and compare it with a tolerance ($abs(score - 1.0) < 1e-9$) in code. Exercise 6 below relies on scaled vectors scoring exactly 1.0, and it rounds for exactly this reason.

## Exercises

Work each one out on paper before reading the answer.

1. **Vector arithmetic.** Let **u** = $[5, -2, 1]$ and **v** = $[-3, 4, 2]$. Compute (a) **u** + **v**, (b) 3**u**, (c) **u** − **v**, and (d) **u** · **v**.

   **Answer.**
   (a) Add component-wise: $[5 + (-3), -2 + 4, 1 + 2] = [2, 2, 3]$.
   (b) Multiply each component by 3: $[15, -6, 3]$.
   (c) Subtract component-wise: $[5 - (-3), -2 - 4, 1 - 2] = [8, -6, -1]$.
   (d) Multiply matching components and sum: $(5)(-3) + (-2)(4) + (1)(2) = -15 - 8 + 2 = -21$. The dot product is negative, meaning the two arrows point in broadly opposing directions (the angle between them is greater than 90°).

2. **Shapes and matrix multiplication.** Matrix **A** is 4×3 and matrix **B** is 3×5. (a) Is **AB** defined, and if so what shape is it? (b) Is **BA** defined? (c) If **X** is a dataset of 200 samples with 12 features and **W** is a weight matrix producing 3 output scores per sample, what shape must **W** be, and what shape is **XW**?

   **Answer.**
   (a) Columns of **A** = 3, rows of **B** = 3. They match, so **AB** is defined, and its shape is (rows of **A**) × (columns of **B**) = **4×5**.
   (b) For **BA**, columns of **B** = 5 and rows of **A** = 4. Since 5 ≠ 4, **BA** is **not defined**. This is a concrete demonstration that matrix multiplication is not commutative — sometimes one order is not even legal.
   (c) **X** is 200×12. For **XW** to be defined, **W** must have 12 rows; for the output to have 3 scores per sample, **W** must have 3 columns. So **W** is **12×3** and **XW** is **200×3**. This is exactly the shape bookkeeping of a neural network layer.

3. **Norms and their difference.** For **v** = $[2, -3, 6]$, compute $||\mathbf{v}||_1$ and $||\mathbf{v}||_2$. Then explain in one sentence why L1 regularization drives model parameters to exactly zero while L2 regularization only shrinks them.

   **Answer.**
   L1: $|2| + |-3| + |6| = 2 + 3 + 6$ = **11**.
   L2: squares are $4 + 9 + 36 = 49$, and $\sqrt (49)$ = **7**.
   The reason for the different regularization behavior: the L1 penalty changes by a *constant* amount for a given change in a parameter no matter how small that parameter already is, so the pressure toward zero never weakens and parameters can be pushed all the way to 0; the L2 penalty is quadratic, so its pressure shrinks in proportion to the parameter, becoming negligible near zero and leaving many tiny-but-nonzero values instead.

4. **Eigenvalues by hand.** Find the eigenvalues and one eigenvector for each, for the matrix

   
$$
\mathbf{A} = [ 4  1 ]
       [ 2  3 ]
$$


   **Answer.**
   **Step 1:** Form $\mathbf{A} - \lambda \mathbf{I} = [[4-\lambda , 1], [2, 3-\lambda ]]$.
   **Step 2:** Take the determinant: $(4-\lambda )(3-\lambda ) - (1)(2)$.
   **Step 3:** Expand: $(4-\lambda )(3-\lambda ) = 12 - 4\lambda  - 3\lambda  + \lambda ² = \lambda ² - 7\lambda  + 12$. Subtracting 2 gives $\lambda ² - 7\lambda  + 10$.
   **Step 4:** Solve $\lambda ² - 7\lambda  + 10 = 0$. Two numbers multiplying to 10 and adding to −7 are −2 and −5, so it factors as $(\lambda  - 2)(\lambda  - 5) = 0$, giving **λ₁ = 5** and **λ₂ = 2**.
   **Step 5:** For λ = 5, $\mathbf{A} - 5I = [[-1, 1], [2, -2]]$. Row 1 gives $-v_1 + v_2 = 0$, so $v_2 = v_1$; take **v** = `[1, 1]`. Check: $\mathbf{A}[1,1] = [4(1)+1(1), 2(1)+3(1)] = [5, 5] = 5[1,1]$ ✓.
   **Step 6:** For λ = 2, $\mathbf{A} - 2I = [[2, 1], [2, 1]]$. Row 1 gives $2v_1 + v_2 = 0$, so $v_2 = -2v_1$; take **v** = $[1, -2]$. Check: $\mathbf{A}[1,-2] = [4(1)+1(-2), 2(1)+3(-2)] = [2, -4] = 2[1,-2]$ ✓.

5. **Verifying an inverse.** For $\mathbf{A} = [[3, 8], [4, 11]]$, compute $\mathbf{A}^{-1}$ and verify your answer by multiplying.

   **Answer.**
   **Step 1:** $det(\mathbf{A}) = (3)(11) - (8)(4) = 33 - 32 = 1$.
   **Step 2:** Swap the diagonal (11 and 3), negate the off-diagonal (8 → −8, 4 → −4): $[[11, -8], [-4, 3]]$.
   **Step 3:** Divide by the determinant, which is 1, so nothing changes: $\mathbf{A}^{-1} = [[11, -8], [-4, 3]]$.
   **Step 4:** Verify. Entry (1,1): $3(11) + 8(-4) = 33 - 32 = 1$ ✓. Entry (1,2): $3(-8) + 8(3) = -24 + 24 = 0$ ✓. Entry (2,1): $4(11) + 11(-4) = 44 - 44 = 0$ ✓. Entry (2,2): $4(-8) + 11(3) = -32 + 33 = 1$ ✓. The product is **I**.

6. **Coding exercise.** Without using NumPy, implement a function $cosine_{similarity}(\mathbf{u}, \mathbf{v})$ in pure Python that returns $(\mathbf{u} \cdot  \mathbf{v}) / (||\mathbf{u}||₂ ||\mathbf{v}||₂)$, reusing the $dot_{product}$ and $l2_norm$ functions from the From-Scratch section. Then implement $most_{similar}(query, candidates)$ that returns the index of the candidate vector most similar to `query`. Test it on $query = [1, 0, 1]$ with $candidates = [[1, 0, 1], [0, 1, 0], [2, 0, 2], [1, 1, 0]]$ and explain why two candidates tie for first place.

   **Answer.**

   ```python
   def cosine_similarity(u, v):
       denominator = l2_norm(u) * l2_norm(v)
       if denominator == 0:
           raise ValueError("cosine similarity is undefined for a zero vector")
       return dot_product(u, v) / denominator


   def most_similar(query, candidates):
       best_index = 0
       best_score = cosine_similarity(query, candidates[0])
       for i in range(1, len(candidates)):
           score = cosine_similarity(query, candidates[i])
           if score > best_score:
               best_score = score
               best_index = i
       return best_index


   query = [1, 0, 1]
   candidates = [[1, 0, 1], [0, 1, 0], [2, 0, 2], [1, 1, 0]]
   for c in candidates:
       print(c, round(cosine_similarity(query, c), 4))
   # [1, 0, 1] 1.0
   # [0, 1, 0] 0.0
   # [2, 0, 2] 1.0
   # [1, 1, 0] 0.5
   print(most_similar(query, candidates))   # 0
   ```

   Candidates 0 and 2 both score exactly 1.0 because `[2, 0, 2]` is just $2 \times  [1, 0, 1]$ — the same *direction*, only twice as long. Cosine similarity divides out both vectors' lengths, so it measures direction alone and is blind to magnitude. That is precisely why it, rather than the raw dot product, is the standard similarity measure for embeddings: a document should not count as more relevant merely because its embedding happens to have a larger magnitude. Verify the 0.5 by hand: $[1,0,1] \cdot  [1,1,0] = 1$, $||[1,0,1]||₂ = \sqrt (2)$, $||[1,1,0]||₂ = \sqrt (2)$, so the similarity is $1 / (\sqrt (2)\cdot \sqrt (2)) = 1/2$.

## Key Takeaways

- A **scalar** is one number, a **vector** is a list of numbers (one index), a **matrix** is a grid (two indices), and a **tensor** is the general case (any number of indices).
- $\sum _{i=1}^{n}$ is just a `for` loop that accumulates a sum; expand it mentally whenever you see it.
- **Vector addition** and **scalar multiplication** work component by component; geometrically they are "travel then travel again" and "stretch."
- The **dot product** $\mathbf{u} \cdot  \mathbf{v} = \sum  u_i v_i$ collapses two vectors into one number, and it means *weighted total*. Geometrically $\mathbf{u} \cdot  \mathbf{v} = ||\mathbf{u}|| ||\mathbf{v}|| cos \theta $, so it also measures similarity: positive means aligned, zero means perpendicular, negative means opposed.
- **Matrix multiplication** $C_{ij} = \sum _k A_{ik} B_{kj}$ is a grid of dot products, and it means *function composition*. The shape rule $(m\times n)(n\times p) \rightarrow  (m\times p)$ is the source of nearly every shape bug in ML code, and matrix multiplication is **not** commutative.
- The **identity matrix I** is the matrix version of the number 1. The **inverse A^{-1}** undoes **A**, and it exists only when $det(\mathbf{A}) \neq  0$; a zero determinant means the matrix squashes space flat and cannot be reversed.
- The **L2 norm** is straight-line length $\sqrt (\sum  v_i²)$; the **L1 norm** is grid-walk length $\sum  |v_i|$. They become L2 (Ridge) and L1 (Lasso) regularization, and L1's constant pull toward zero is what makes it produce sparse models.
- **Eigenvectors** are the directions a matrix leaves pointing the same way; **eigenvalues** are the factors by which those directions get stretched. Find them by solving $det(\mathbf{A} - \lambda \mathbf{I}) = 0$, then substituting each *λ* back into $(\mathbf{A} - \lambda \mathbf{I})\mathbf{v} = 0$.
- In NumPy, `@` is matrix multiplication and $*$ is element-wise multiplication. Confusing them produces silently wrong results.

## Further Reading

- **Gilbert Strang, *Introduction to Linear Algebra*** — the standard undergraduate text; the chapters on matrix multiplication, determinants, and eigenvalues cover this material at full depth, including the proofs deliberately omitted here (such as the spectral theorem).
- **MIT OpenCourseWare 18.06, *Linear Algebra* (Gilbert Strang)** — free video lectures matching the book above; Lectures 1-3 (vectors and elimination) and 21-22 (eigenvalues) map directly onto this chapter.
- **3Blue1Brown, *Essence of Linear Algebra*** — a short animated video series that builds the geometric intuition for linear transformations, determinants, and eigenvectors. If the geometric picture in this chapter felt thin, watch this.
- **Goodfellow, Bengio, and Courville, *Deep Learning*, Chapter 2** — a compact, ML-oriented linear algebra review, including norms and eigendecomposition, written in exactly the notation used in later parts of this book.
- **The NumPy documentation on broadcasting** (`numpy.org/doc/stable/user/basics.broadcasting.html`) — the one NumPy behavior not covered in this chapter that you will need constantly, governing what happens when you combine arrays of different but compatible shapes.

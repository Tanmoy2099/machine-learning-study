# Calculus

## Intuition

Training a machine learning model means repeatedly asking one question: *if I nudge this number, does the model get better or worse, and by how much?*

Imagine you are standing on a foggy hillside at night, trying to reach the lowest point in the valley. You cannot see the valley. All you can do is feel the ground right where you stand and notice which way it slopes. If the ground tilts down to your left, you step left. Then you feel again, and step again. That is the entire algorithm behind training essentially every model in this book, and calculus is the mathematics of "which way does the ground slope right here."

The specific quantity we need is called the **derivative**. A model has a number attached to it — the **loss** — that measures how wrong its predictions are; low loss is good. The model also has thousands or billions of adjustable numbers called **parameters**. The derivative of the loss with respect to one parameter tells you: if I increase that parameter by a tiny amount, does the loss go up or down, and at what rate? Knowing that for every parameter tells you exactly how to nudge every parameter to make the loss smaller. Collect all those individual answers into one vector and you have the **gradient**, the single most important object in machine learning.

The other idea in this chapter is the **chain rule**. A neural network is a stack of functions: the input goes into layer 1, layer 1's output goes into layer 2, layer 2's output goes into layer 3, and the last output goes into the loss. To know how a parameter buried in layer 1 affects the final loss, you have to trace its influence through every layer above it. The chain rule is the rule for doing that trace, and the backpropagation algorithm that trains every deep network is nothing but the chain rule applied systematically. If you learn one thing in this chapter thoroughly, make it the chain rule.

The chapter assumes you have never seen a derivative. Every symbol is defined where it first appears, and every rule is both derived and applied to concrete numbers.

## The Math

### Functions and Notation

A **function** is a rule that takes an input number and produces an output number. We write $f(\mathbf{x}) = x^2$ to mean "the function named *f* takes an input, which we are calling *x*, and returns that input squared." Feeding in a specific number is called **evaluating**: $f(3) = 3^2 = 9$.

Graphically, we draw the input *x* along a horizontal axis and the output $f(\mathbf{x})$ along a vertical axis; the collection of all points `(x, f(x))` forms a curve. For $f(\mathbf{x}) = x^2$ that curve is a U-shape (a parabola) with its lowest point at $\mathbf{x} = 0$.

Some functions used constantly in this book:

- $f(\mathbf{x}) = c$ — a **constant** function, returning the same number no matter the input. Its graph is a flat horizontal line.
- $f(\mathbf{x}) = \mathbf{x}^n$ — a **power** function. $\mathbf{x}^2$ is *x* times itself; $\mathbf{x}^3$ is *x* times itself three times; $\mathbf{x}^1 = \mathbf{x}$; $\mathbf{x}^0 = 1$.
- $f(\mathbf{x}) = e^\mathbf{x}$ — the **exponential** function, where $e \approx 2.71828$ is a fixed constant (like *π*). It grows extremely fast and appears in the sigmoid and softmax functions later.
- $f(\mathbf{x}) = \ln(\mathbf{x})$ — the **natural logarithm**, the inverse of $e^\mathbf{x}$: if $e^a = b$, then $\ln(b) = a$. Defined only for $\mathbf{x} > 0$. It appears in every classification loss function in this book.

### Slope: The Idea Behind the Derivative

For a *straight line*, "how steep is it" is easy: pick two points on the line, and compute


$$
\text{slope} = \frac{\text{change in output}}{\text{change in input}} = \frac{y_2 - y_1}{x_2 - x_1}
$$


This is often said as "rise over run." A slope of 2 means the line goes up 2 units for every 1 unit right. A slope of -0.5 means it goes *down* half a unit for every unit right. A slope of 0 means flat.

For a *curve*, steepness changes from point to point — the parabola $\mathbf{x}^2$ is steeply downward on the left, flat at the bottom, and steeply upward on the right. So asking "what is the slope of $\mathbf{x}^2$" is not a well-formed question. The well-formed question is "what is the slope of $\mathbf{x}^2$ *at the point x = 3*," and answering it is what the derivative does.

The trick: pick the point you care about, pick a second point a tiny distance *h* away, compute the ordinary slope between those two points, and then shrink *h* toward zero. As *h* shrinks, the line through the two points swings around until it just grazes the curve at your point — this grazing line is the **tangent line**, and its slope is the derivative.

### The Limit Definition of the Derivative

**The formula.** The derivative of *f* at the point *x*, written $f'(\mathbf{x})$ (read "f prime of x") or $\frac{df}{dx}$, is


$$
f'(\mathbf{x}) = \lim_{h \to 0} \frac{f(\mathbf{x}+h) - f(\mathbf{x})}{h}
$$


The symbol $\lim_{h\to 0}$ means "the value this expression approaches as *h* gets closer and closer to zero, without ever setting *h* exactly to zero" (setting it to zero would give 0/0, which is meaningless). The fraction inside is exactly rise-over-run between the point $\mathbf{x}$ and the nearby point $\mathbf{x} + h$.

Two notations for the same thing, both used in this book and everywhere in ML:
- $f'(\mathbf{x})$ — Lagrange notation, compact, good for single-variable functions.
- $\frac{df}{dx}$ — Leibniz notation, read "the derivative of *f* with respect to *x*." Its virtue is that it names which variable you are differentiating with respect to, which becomes essential once there is more than one.

**Derivation, step by step: the derivative of $f(\mathbf{x}) = x²$.**

**Step 1: Write down the definition with our specific function substituted in.**


$$
f'(\mathbf{x}) = lim_{h\rightarrow 0} ( (\mathbf{x} + h)^2 - \mathbf{x}^2 ) / h
$$


**Step 2: Expand $(\mathbf{x} + h)²$.** Multiplying it out: $(\mathbf{x} + h)(\mathbf{x} + h) = \mathbf{x}\cdot \mathbf{x} + \mathbf{x}\cdot h + h\cdot \mathbf{x} + h\cdot h = x² + 2xh + h²$.


$$
f'(\mathbf{x}) = lim_{h\rightarrow 0} ( \mathbf{x}^2 + 2xh + h^2 - \mathbf{x}^2 ) / h
$$


**Step 3: Cancel the $\mathbf{x}^2$ terms.** We have $+x²$ and $-x²$ in the numerator, which sum to zero:


$$
f'(\mathbf{x}) = lim_{h\rightarrow 0} ( 2xh + h^2 ) / h
$$


**Step 4: Factor $h$ out of the numerator and cancel it with the denominator.** The numerator is $h(2x + h)$, so:


$$
f'(\mathbf{x}) = lim_{h\rightarrow 0} ( h(2x + h) ) / h = lim_{h\rightarrow 0} (2x + h)
$$


This cancellation is the crucial move: it is legal because *h* is close to zero but never actually zero, so dividing by it is allowed. Notice the awkward 0/0 has now disappeared.

**Step 5: Now let $h$ go to zero.** The expression $2x + h$ clearly approaches `2x`.


$$
f'(\mathbf{x}) = 2x
$$


**Worked numeric example.** What is the slope of $f(\mathbf{x}) = x²$ at $\mathbf{x} = 3$?

**Step 1:** Apply the result just derived: $f'(\mathbf{x}) = 2x$.

**Step 2:** Substitute $\mathbf{x} = 3$: $f'(3) = 2 \times  3 = 6$.

**Step 3:** Interpret it. The curve at $\mathbf{x} = 3$ is rising at a rate of 6 vertical units per horizontal unit. Nudging *x* up by 0.01 should raise $f(\mathbf{x})$ by roughly $6 \times  0.01 = 0.06$.

**Step 4:** Sanity-check that interpretation numerically. $f(3) = 9$ and $f(3.01) = 3.01² = 9.0601$. The actual rise is $9.0601 - 9 = 0.0601$, versus the predicted 0.06. Close, and the small excess (0.0001) is the curvature the straight-line approximation ignores.

**Step 5:** Watch the limit converge by shrinking *h*:

| *h* | $(f(3+h) - f(3)) / h$ | computation |
|---|---|---|
| 1 | 7 | $(16 - 9)/1$ |
| 0.1 | 6.1 | $(9.61 - 9)/0.1$ |
| 0.01 | 6.01 | $(9.0601 - 9)/0.01$ |
| 0.001 | 6.001 | $(9.006001 - 9)/0.001$ |

The values march toward 6, exactly as the algebra predicted. That is what a limit is: not a value we plug in, but a value we close in on.

### The Power Rule

Applying the limit definition every time would be exhausting. In practice you memorize a handful of rules. The most-used one:


$$
if f(\mathbf{x}) = \mathbf{x}^n     then     f'(\mathbf{x}) = n \cdot  \mathbf{x}^(n-1)
$$


In words: bring the exponent down in front as a multiplier, then reduce the exponent by one.

Two companion rules, both easy to believe:
- **Constant rule:** if $f(\mathbf{x}) = c$ then $f'(\mathbf{x}) = 0$. A flat line has zero slope; changing the input changes nothing.
- **Constant-multiple and sum rules:** $d/dx [c \cdot  f(\mathbf{x})] = c \cdot  f'(\mathbf{x})$ and $d/dx [f(\mathbf{x}) + g(\mathbf{x})] = f'(\mathbf{x}) + g'(\mathbf{x})$. Constants ride along untouched, and sums differentiate term by term.

**Derivation, step by step (for $n = 3$, to see the mechanism).**

**Step 1:** Start from the definition with $f(\mathbf{x}) = x³$: $f'(\mathbf{x}) = lim_{h\rightarrow 0} ((\mathbf{x}+h)³ - x³)/h$.

**Step 2:** Expand $(\mathbf{x} + h)³$. Multiply $(\mathbf{x}+h)²= x² + 2xh + h²$ by $(\mathbf{x} + h)$ again: $x³ + 2x²h + xh² + x²h + 2xh² + h³ = x³ + 3x²h + 3xh² + h³$.

**Step 3:** Subtract $\mathbf{x}^3$, which cancels the leading term: the numerator becomes $3x²h + 3xh² + h³$.

**Step 4:** Factor out *h*: $h(3x² + 3xh + h²)$, and cancel against the denominator's *h*, leaving $3x² + 3xh + h²$.

**Step 5:** Let $h \rightarrow  0$. Every term still containing an *h* vanishes, leaving $f'(\mathbf{x}) = 3x²$. That matches the rule: $n = 3$ comes down front, and the exponent drops to 2.

**Step 6:** The same expansion for general *n* always produces one term $n\cdot \mathbf{x}^(n-1)\cdot h$ (from choosing the *h* exactly once) plus terms containing $h^2$ or higher; after dividing by *h* and letting $h \rightarrow  0$, only $n\cdot \mathbf{x}^(n-1)$ survives. Hence the general rule.

**Worked numeric example.** Differentiate $f(\mathbf{x}) = 5x⁴ - 3x² + 7$ and evaluate the derivative at $\mathbf{x} = 2$.

**Step 1: Differentiate the first term.** For $5x^4$, the constant 5 rides along and the power rule handles $\mathbf{x}^4$: $5 \cdot  4x³ = 20x³$.

**Step 2: Differentiate the second term.** For $-3x²$: $-3 \cdot  2x = -6x$.

**Step 3: Differentiate the third term.** `7` is a constant, so its derivative is `0`.

**Step 4: Combine using the sum rule.** $f'(\mathbf{x}) = 20x³ - 6x + 0 = 20x³ - 6x$.

**Step 5: Evaluate at $\mathbf{x} = 2$.** $20 \cdot  2³ = 20 \cdot  8 = 160$, and $6 \cdot  2 = 12$, so $f'(2) = 160 - 12 = 148$.

**Step 6: Interpret.** At $\mathbf{x} = 2$ this function is climbing steeply — 148 units of output per unit of input. Nudging *x* from 2 to 2.001 should raise the output by about $148 \times  0.001 = 0.148$. (Check: $f(2) = 80 - 12 + 7 = 75$, and $f(2.001) \approx  5(16.032...) - 3(4.004) + 7 \approx  75.148$.)

### The Product Rule

When two functions are *multiplied*, their derivatives do not simply multiply. The correct rule is:


$$
if f(\mathbf{x}) = \mathbf{u}(\mathbf{x}) \cdot  \mathbf{v}(\mathbf{x})     then     f'(\mathbf{x}) = \mathbf{u}'(\mathbf{x})\cdot \mathbf{v}(\mathbf{x}) + \mathbf{u}(\mathbf{x})\cdot \mathbf{v}'(\mathbf{x})
$$


Say it out loud as: "derivative of the first times the second, plus the first times the derivative of the second."

**Derivation, step by step.**

**Step 1:** Start from the definition: $f'(\mathbf{x}) = lim_{h\rightarrow 0} ( \mathbf{u}(\mathbf{x}+h)\mathbf{v}(\mathbf{x}+h) - \mathbf{u}(\mathbf{x})\mathbf{v}(\mathbf{x}) ) / h$.

**Step 2:** Use a standard trick — add and subtract the same quantity, which changes nothing but lets us group terms. Insert $- \mathbf{u}(\mathbf{x})\mathbf{v}(\mathbf{x}+h) + \mathbf{u}(\mathbf{x})\mathbf{v}(\mathbf{x}+h)$ into the numerator:


$$
\mathbf{u}(\mathbf{x}+h)\mathbf{v}(\mathbf{x}+h) - \mathbf{u}(\mathbf{x})\mathbf{v}(\mathbf{x}+h) + \mathbf{u}(\mathbf{x})\mathbf{v}(\mathbf{x}+h) - \mathbf{u}(\mathbf{x})\mathbf{v}(\mathbf{x})
$$


**Step 3: Group the four terms into two pairs and factor each pair.** The first two share $\mathbf{v}(\mathbf{x}+h)$; the last two share $\mathbf{u}(\mathbf{x})$:


$$
\mathbf{v}(\mathbf{x}+h)\cdot [\mathbf{u}(\mathbf{x}+h) - \mathbf{u}(\mathbf{x})]  +  \mathbf{u}(\mathbf{x})\cdot [\mathbf{v}(\mathbf{x}+h) - \mathbf{v}(\mathbf{x})]
$$


**Step 4: Divide the whole thing by $h$,** distributing it across both groups:


$$
\mathbf{v}(\mathbf{x}+h) \cdot  [\mathbf{u}(\mathbf{x}+h) - \mathbf{u}(\mathbf{x})]/h  +  \mathbf{u}(\mathbf{x}) \cdot  [\mathbf{v}(\mathbf{x}+h) - \mathbf{v}(\mathbf{x})]/h
$$


**Step 5: Let $h \rightarrow  0$ and read off each piece.** The bracket in the first group is the definition of $\mathbf{u}'(\mathbf{x})$. The bracket in the second is the definition of $\mathbf{v}'(\mathbf{x})$. And $\mathbf{v}(\mathbf{x}+h)$ approaches $\mathbf{v}(\mathbf{x})$. So the whole expression approaches:


$$
f'(\mathbf{x}) = \mathbf{v}(\mathbf{x})\cdot \mathbf{u}'(\mathbf{x}) + \mathbf{u}(\mathbf{x})\cdot \mathbf{v}'(\mathbf{x})
$$


which, reordered, is the product rule. The intuition: the product changes for two independent reasons — because *u* changed (with *v* along for the ride) and because *v* changed (with *u* along for the ride) — so you add the two contributions.

**Worked numeric example.** Differentiate $f(\mathbf{x}) = (x² + 1)(3x - 2)$ and evaluate at $\mathbf{x} = 2$.

**Step 1: Name the two factors.** $\mathbf{u}(\mathbf{x}) = x² + 1$ and $\mathbf{v}(\mathbf{x}) = 3x - 2$.

**Step 2: Differentiate each separately.** By the power and constant rules, $\mathbf{u}'(\mathbf{x}) = 2x$ and $\mathbf{v}'(\mathbf{x}) = 3$.

**Step 3: Assemble with the product rule.**


$$
f'(\mathbf{x}) = \mathbf{u}'\mathbf{v} + uv' = (2x)(3x - 2) + (\mathbf{x}^2 + 1)(3)
$$


**Step 4: Expand and simplify.** $(2x)(3x - 2) = 6x² - 4x$, and $(x² + 1)(3) = 3x² + 3$. Adding: $f'(\mathbf{x}) = 9x² - 4x + 3$.

**Step 5: Evaluate at $\mathbf{x} = 2$.** $9 \cdot  4 = 36$, $4 \cdot  2 = 8$, so $f'(2) = 36 - 8 + 3 = 31$.

**Step 6: Verify by an independent route.** Expand the original product first: $(x² + 1)(3x - 2) = 3x³ - 2x² + 3x - 2$. Now differentiate term by term with the power rule: $9x² - 4x + 3 - 0 = 9x² - 4x + 3$. Identical to Step 4, confirming the product rule gave the right answer.

### The Chain Rule

This is the rule that makes deep learning possible. It handles **composed** functions — a function applied to the output of another function, written $f(g(\mathbf{x}))$.


$$
if \mathbf{y} = f(g(\mathbf{x}))     then     \frac{dy}{dx} = f'(g(\mathbf{x})) \cdot  g'(\mathbf{x})
$$


In Leibniz notation, letting $\mathbf{u} = g(\mathbf{x})$, it reads more memorably:


$$
\frac{dy}{dx} = (\frac{dy}{du}) \cdot  (\frac{du}{dx})
$$


That form makes the meaning obvious: rates of change *multiply* along a chain.

**Derivation, step by step (intuitive, and the standard one used in practice).**

**Step 1:** Think of it with units. Suppose a car's fuel use *y* depends on engine speed *u*, and engine speed *u* depends on the accelerator position *x*.

**Step 2:** Suppose $dy/du = 3$ — each extra unit of engine speed costs 3 extra units of fuel.

**Step 3:** Suppose $du/dx = 10$ — each unit of accelerator movement adds 10 units of engine speed.

**Step 4:** Then moving the accelerator by 1 unit adds 10 units of engine speed, and each of those 10 costs 3 fuel, for $10 \times  3 = 30$ extra fuel per unit of accelerator. So $dy/dx = 30 = (dy/du)(du/dx)$.

**Step 5:** The algebraic version says the same thing. Write the change in *y* over the change in *x* as $(Δy/Δu) \cdot  (Δu/Δx)$ — legal, since the $\Delta \mathbf{u}$ factors cancel — and then let all the changes shrink to zero. Each ratio becomes its derivative, giving $dy/dx = (dy/du)(du/dx)$. (Making that cancellation rigorous requires care when $Δu = 0$; the careful version is the standard textbook proof, pointed to in Further Reading. The result is the **chain rule**, and we will use it constantly.)

**Step 6:** For longer chains, the rule simply extends: if $\mathbf{y}$ depends on $\mathbf{u}$, $\mathbf{u}$ on $\mathbf{v}$, and $\mathbf{v}$ on $\mathbf{x}$, then $dy/dx = (dy/du)(du/dv)(dv/dx)$. This is exactly backpropagation through a 3-layer network — multiply the local rate of change at each layer, from the output backward to the input.

**Worked numeric example 1.** Differentiate $f(\mathbf{x}) = (3x² + 1)⁵$ and evaluate at $\mathbf{x} = 1$.

**Step 1: Identify the inner and outer functions.** The inner function is $\mathbf{u} = g(\mathbf{x}) = 3x² + 1$. The outer function is $f(\mathbf{u}) = u⁵$. (Test: to compute the value by hand, you would compute $3x²+1$ *first*, then raise it to the fifth power — the thing you do first is the inner function.)

**Step 2: Differentiate the outer function with respect to $\mathbf{u}$.** By the power rule, $df/du = 5u⁴$.

**Step 3: Differentiate the inner function with respect to $\mathbf{x}$.** $du/dx = 6x$ (the power rule on $3x^2$ gives `6x`; the constant 1 gives 0).

**Step 4: Multiply them, then substitute the inner function back in for $\mathbf{u}$.**


$$
\frac{df}{dx} = 5u^4 \cdot  6x = 30x\cdot (3x^2 + 1)^4
$$


**Step 5: Evaluate at $\mathbf{x} = 1$.** First the inner value: $\mathbf{u} = 3(1)² + 1 = 4$. Then $u⁴ = 4⁴ = 256$. Then $df/dx = 30 \cdot  1 \cdot  256 = 7680$.

**Step 6: Sanity-check the magnitude.** $f(1) = 4⁵ = 1024$, and $f(1.001) = (3(1.002001) + 1)⁵ = (4.006003)⁵ \approx  1031.7$. The rise is about 7.7 for a step of 0.001, i.e. a rate of about 7700 — matching 7680 to the accuracy this crude check can offer.

**Worked numeric example 2: the derivative of the sigmoid function.** You will need this exact result in Part 3 (logistic regression) and Part 4 (neural networks), so it is worth doing now. The **sigmoid** is


$$
\sigma (\mathbf{x}) = 1 / (1 + e^(-\mathbf{x}))
$$


It squashes any real number into the range between 0 and 1, which is why it is used to turn a model's raw score into a probability. You need one memorized fact: **the derivative of $e^\mathbf{x}$ is $e^\mathbf{x}$** — the exponential function is its own derivative, which is what makes *e* special.

**Step 1: Rewrite the sigmoid as a composition so the chain rule applies.** Let $\mathbf{u} = 1 + e^(-\mathbf{x})$. Then $\sigma  = 1/\mathbf{u} = \mathbf{u}^(-1)$.

**Step 2: Differentiate the outer function.** By the power rule with $n = -1$: $d\sigma /du = -1 \cdot  \mathbf{u}^(-2) = -1/u²$.

**Step 3: Differentiate the inner function.** $du/dx = d/dx[1] + d/dx[e^(-\mathbf{x})]$. The 1 gives 0. For $e^(-\mathbf{x})$, apply the chain rule again: the outer is $e^\mathbf{w}$ with derivative $e^\mathbf{w}$, the inner is $\mathbf{w} = -\mathbf{x}$ with derivative $-1$, so $d/dx e^(-\mathbf{x}) = e^(-\mathbf{x}) \cdot  (-1) = -e^(-\mathbf{x})$. Hence $du/dx = -e^(-\mathbf{x})$.

**Step 4: Multiply.**


$$
d\sigma /dx = (-1/\mathbf{u}^2) \cdot  (-e^(-\mathbf{x})) = e^(-\mathbf{x}) / (1 + e^(-\mathbf{x}))^2
$$


The two minus signs cancel, so the sigmoid's slope is always positive — it never decreases.

**Step 5: Rewrite it in the famous compact form.** Split the fraction as a product:


$$
e^(-\mathbf{x}) / (1 + e^(-\mathbf{x}))^2  =  [ 1 / (1 + e^(-\mathbf{x})) ] \cdot  [ e^(-\mathbf{x}) / (1 + e^(-\mathbf{x})) ]
$$


The first bracket is exactly $\sigma (\mathbf{x})$. For the second bracket, note that $e^(-\mathbf{x}) = (1 + e^(-\mathbf{x})) - 1$, so


$$
e^(-\mathbf{x}) / (1 + e^(-\mathbf{x})) = 1 - 1/(1 + e^(-\mathbf{x})) = 1 - \sigma (\mathbf{x})
$$


Therefore:


$$
\sigma '(\mathbf{x}) = \sigma (\mathbf{x}) \cdot  (1 - \sigma (\mathbf{x}))
$$


This is a remarkably convenient result: once you have computed the sigmoid's *value*, its derivative costs one subtraction and one multiplication. Neural network code exploits this constantly.

**Step 6: Evaluate at $\mathbf{x} = 0$.** $e^0 = 1$, so $\sigma (0) = 1/(1+1) = 0.5$. Then $\sigma '(0) = 0.5 \times  (1 - 0.5) = 0.25$. Cross-check with the un-simplified form: $e^0 / (1 + e^0)² = 1 / 4 = 0.25$ ✓. The sigmoid is steepest at $\mathbf{x} = 0$ — where the model is most uncertain — and flattens toward 0 slope far out in either direction, which is the origin of the "vanishing gradient" problem discussed in Part 4.

### Partial Derivatives

Real models have many parameters, not one. A function of several inputs, like $f(\mathbf{x}, \mathbf{y})$, has a different slope in each input direction. A **partial derivative** measures the slope with respect to *one* input while **holding all the others fixed**. The notation swaps the straight $d$ for a curly $\partial $ (read "partial" or "del"):


$$
\partial f/\partial \mathbf{x}     the partial derivative of f with respect to \mathbf{x}
\partial f/\partial \mathbf{y}     the partial derivative of f with respect to \mathbf{y}
$$


**The formula.** Nothing new is needed:


$$
\partial f/\partial \mathbf{x} = lim_{h\rightarrow 0} ( f(\mathbf{x} + h, \mathbf{y}) - f(\mathbf{x}, \mathbf{y}) ) / h
$$


Note that only *x* moves; *y* appears unchanged in both terms. That is the entire content of "holding *y* fixed."

**Derivation, step by step (why the mechanical rule is "treat other variables as constants").**

**Step 1:** In the limit above, *y* never changes — it is the same number in $f(\mathbf{x}+h, \mathbf{y})$ and in $f(\mathbf{x}, \mathbf{y})$.

**Step 2:** From the point of view of this computation, then, *y* is not a variable at all; it is a fixed number that happens to be spelled with a letter.

**Step 3:** So every ordinary single-variable rule applies unchanged, with *y* treated exactly like the constant 7 or the constant −2.

**Step 4:** Practically: to compute $\frac{\partial f}{\partial x}$, mentally replace every *y* with a number, differentiate normally with respect to *x*, then put the *y* back. A term with no *x* in it at all (like $3y^2$) is entirely constant and differentiates to 0.

**Worked numeric example.** Let


$$
f(\mathbf{x}, \mathbf{y}) = \mathbf{x}^2y + 3y^2 + 2x
$$


Compute both partial derivatives and evaluate them at the point $(\mathbf{x}, \mathbf{y}) = (2, 3)$.

**Step 1: Compute ∂f/∂x, treating y as a constant.**
- Term $\mathbf{x}^2y$: the *y* is a constant multiplier, so this is (constant)·$\mathbf{x}^2$, whose derivative is (constant)·`2x` = `2xy`.
- Term $3y^2$: contains no *x* at all, so it is entirely constant. Derivative: `0`.
- Term `2x`: derivative is `2`.


$$
\partial f/\partial \mathbf{x} = 2xy + 0 + 2 = 2xy + 2
$$


**Step 2: Compute ∂f/∂y, treating x as a constant.**
- Term $\mathbf{x}^2y$: the $\mathbf{x}^2$ is a constant multiplier on $\mathbf{y}$, whose derivative is 1, giving $\mathbf{x}^2$.
- Term $3y^2$: power rule gives $3 \cdot  2y = 6y$.
- Term `2x`: contains no *y*, so it is constant. Derivative: `0`.


$$
\partial f/\partial \mathbf{y} = \mathbf{x}^2 + 6y + 0 = \mathbf{x}^2 + 6y
$$


**Step 3: Evaluate ∂f/∂x at (2, 3).** $2(2)(3) + 2 = 12 + 2 = 14$.

**Step 4: Evaluate ∂f/∂y at (2, 3).** $(2)² + 6(3) = 4 + 18 = 22$.

**Step 5: Interpret both numbers.** At the point (2, 3), holding *y* at 3 and increasing *x* slightly makes *f* grow at a rate of 14 per unit. Holding *x* at 2 and increasing *y* slightly makes *f* grow at a rate of 22 per unit. So *f* is currently more sensitive to *y* than to *x* — a small change in *y* buys a bigger change in the output.

**Step 6: Verify numerically.** $f(2, 3) = (4)(3) + 3(9) + 2(2) = 12 + 27 + 4 = 43$. Now nudge *x*: $f(2.01, 3) = (4.0401)(3) + 27 + 4.02 = 12.1203 + 27 + 4.02 = 43.1403$, a rise of `0.1403` for a step of `0.01` — a rate of about 14.03, matching the predicted 14. Now nudge *y* instead: $f(2, 3.01) = 4(3.01) + 3(9.0601) + 4 = 12.04 + 27.1803 + 4 = 43.2203$, a rise of `0.2203` for a step of `0.01` — a rate of about 22.03, matching the predicted 22. Both partials check out.

### The Gradient

Collecting all the partial derivatives of a multi-input function into a single vector gives the **gradient**, written $\nabla f$ (the symbol $\nabla $ is called "nabla" or "del"):


$$
\nabla f(x_1, x_2, \dots, x_n) = [ \partial f/\partial x_1 , \partial f/\partial x_2 , \dots , \partial f/\partial x_n ]
$$


The gradient is a *vector* — exactly the object from the linear algebra chapter — with one component per input variable. It is evaluated at a point, and it changes from point to point.

**Worked numeric example.** For the same $f(\mathbf{x}, \mathbf{y}) = x²y + 3y² + 2x$:

**Step 1: Write the gradient symbolically** by stacking the partials computed above:


$$
\nabla f(\mathbf{x}, \mathbf{y}) = [ 2xy + 2 , \mathbf{x}^2 + 6y ]
$$


**Step 2: Evaluate at (2, 3)** using the numbers from Step 3 and Step 4 above:


$$
\nabla f(2, 3) = [ 14 , 22 ]
$$


**Step 3: Evaluate at a different point, (0, 0),** to see that the gradient varies: $\partial f/\partial \mathbf{x} = 2(0)(0) + 2 = 2$ and $\partial f/\partial \mathbf{y} = 0² + 6(0) = 0$, so $\nabla f(0, 0) = [2, 0]$. At the origin the function is completely flat in the *y* direction and rising in the *x* direction.

**Step 4: Compute the gradient's magnitude at (2, 3)** using the L2 norm from the linear algebra chapter: $||[14, 22]||₂ = \sqrt (14² + 22²) = \sqrt (196 + 484) = \sqrt (680) \approx  26.08$. This number is the *steepest rate of increase available at that point* — you cannot make *f* grow faster than 26.08 per unit of movement, no matter which direction you step.

### Why the Gradient Points Uphill (Steepest Ascent)

Here is the fact that all of training depends on:

> **The gradient $\nabla f$ evaluated at a point gives the direction in which $f$ increases fastest from that point, and its length is that fastest rate of increase.** Consequently $-\nabla f$ is the direction of fastest *decrease*.

This is a **named classical result** (the *directional derivative theorem*, sometimes stated via the Cauchy-Schwarz inequality). We will not prove it — see Further Reading for a full treatment — but here is why it is believable, step by step.

**Step 1:** Suppose you stand at a point and step a tiny distance in some direction described by a unit vector **d** (a vector of length 1 giving your heading). How much does *f* change?

**Step 2:** Each component of your step contributes according to that direction's sensitivity: moving $d_1$ in the *x* direction contributes about $(\partial f/\partial \mathbf{x})\cdot d_1$, moving $d_2$ in the *y* direction contributes about $(\partial f/\partial \mathbf{y})\cdot d_2$, and so on.

**Step 3:** The total change is the sum of those contributions, which is exactly a dot product:


$$
rate of change in direction d  =  \nabla f \cdot  d
$$


This quantity is called the **directional derivative**.

**Step 4:** Now recall the geometric form of the dot product from the linear algebra chapter: $\nabla f \cdot  d = ||\nabla f|| ||d|| cos \theta $, where *θ* is the angle between the gradient and your heading. Since **d** has length 1, this is just $||\nabla f|| cos \theta $.

**Step 5:** You get to choose **d**, so you get to choose *θ*. The factor $||\nabla f||$ is fixed at your current point. So the rate is maximized exactly when $cos \theta $ is as large as possible, which happens at $cos \theta  = 1$, i.e. $\theta  = 0$ — pointing *the same way as the gradient*. At that heading the rate equals $||\nabla f||$.

**Step 6:** Symmetrically, the rate is most negative when $cos \theta  = -1$, i.e. pointing *opposite* to the gradient, giving rate $-||\nabla f||$. And when $\theta  = 90°$, $cos \theta  = 0$ and *f* does not change at all — moving perpendicular to the gradient keeps you at the same height, which is what a contour line on a map is.

**Worked numeric example.** At `(2, 3)` we found $\nabla f = [14, 22]$, with $||\nabla f|| \approx  26.08$.

**Step 1: Compute the unit vector pointing along the gradient** by dividing by the magnitude: $d = [14/26.08, 22/26.08] \approx  [0.5368, 0.8435]$.

**Step 2: Compute the directional derivative in that direction:** $\nabla f \cdot  d = 14(0.5368) + 22(0.8435) = 7.515 + 18.557 = 26.07$, which equals $||\nabla f||$ up to rounding — the maximum possible, as claimed.

**Step 3: Compare with a different direction, straight along the x-axis,** $d = [1, 0]$: $\nabla f \cdot  d = 14(1) + 22(0) = 14$. Much less than 26.08 — moving purely in *x* wastes the *y* sensitivity.

**Step 4: Compare with the perpendicular direction** $d = [-0.8435, 0.5368]$ (obtained by swapping the components of the unit gradient and negating one — check it is perpendicular: $0.5368(-0.8435) + 0.8435(0.5368) = 0$): $\nabla f \cdot  d = 14(-0.8435) + 22(0.5368) = -11.81 + 11.81 = 0$. Zero change, confirming that perpendicular-to-the-gradient means "along a contour."

**Step 5: Draw the ML conclusion.** If *f* is a loss we want to *minimize*, we should step in the direction $-\nabla f = [-14, -22]$, scaled down by a small factor so we do not overshoot. That is **gradient descent**, and the next chapter builds it out in full.

## Where This Is Used in Machine Learning

**Training any model at all.** Every model in this book is trained by computing the gradient of a loss function with respect to the model's parameters and stepping against it. Linear regression, logistic regression, neural networks, and multi-billion-parameter language models all use the identical loop: forward pass to compute loss, backward pass to compute gradients, update parameters, repeat.

**Backpropagation (Part 4).** Backprop is the chain rule with bookkeeping. A network computes $loss(layer_3(layer_2(layer_1(\mathbf{x}))))$; to get the derivative of the loss with respect to a weight in layer 1, you multiply together the local derivatives of the loss, layer 3, layer 2, and layer 1 — exactly $(\frac{dL}{du})(\frac{du}{dv})(\frac{dv}{dw})$. Every automatic differentiation framework (PyTorch, JAX, TensorFlow) is an implementation of this chapter's chain rule that keeps track of the graph for you.

**Activation function design (Parts 4-5).** Whether an activation function is usable depends entirely on its derivative. The sigmoid's derivative $\sigma (1-\sigma )$ peaks at 0.25 and approaches 0 in both tails; multiply many such factors together through a deep chain and the gradient shrinks toward nothing — the **vanishing gradient problem**. ReLU was adopted largely because its derivative is exactly 1 for positive inputs, so it does not shrink the chain. That whole design argument is a calculus argument.

**Loss function choice (Part 2 and Part 3).** Squared error $(\mathbf{y} - ŷ)²$ has derivative $-2(\mathbf{y} - ŷ)$ — smooth, and proportional to the error, which makes it well-behaved for regression. Cross-entropy loss combined with a sigmoid output gives a derivative that simplifies to just $(ŷ - \mathbf{y})$, which is both elegant and numerically stable. These simplifications are chain-rule computations.

**Learning rate schedules and optimizers (Part 5).** Momentum, RMSProp, and Adam are all rules for turning a history of gradients into a better step direction. Understanding them requires being comfortable with what a gradient is and what its magnitude means.

**Model interpretability (Part 7).** Saliency maps answer "which input pixels most affect this prediction?" by computing the gradient of the output with respect to the *input* rather than the parameters. Same math, different variable held fixed.

## Diagrams

**Diagram 1: The tangent line and the limit process.** The derivative at a point is the limiting slope of the line through two nearby points as the second point slides toward the first.

```mermaid
flowchart TD
    A["Curve f(x) = x^2, we want the slope AT x = 3"] --> B["Pick a second point at x = 3 + h"]
    B --> C["Draw the line through (3, f(3)) and (3+h, f(3+h))<br/>Its slope is (f(3+h) - f(3)) / h"]
    C --> D1["h = 1: slope = (16-9)/1 = 7"]
    C --> D2["h = 0.1: slope = (9.61-9)/0.1 = 6.1"]
    C --> D3["h = 0.01: slope = (9.0601-9)/0.01 = 6.01"]
    D1 --> E["Shrink h toward 0"]
    D2 --> E
    D3 --> E
    E --> F["The secant line settles onto the TANGENT line,<br/>which touches the curve at exactly one point"]
    F --> G["Slope of the tangent = f'(3) = 2 times 3 = 6"]
```

**Diagram 2: The chain rule as a composition of nodes.** Mermaid cannot draw a 3D surface, so a gradient-on-a-surface picture is represented here as the *sequence of operations* whose rates multiply — which is exactly how a framework represents it internally too.

```mermaid
flowchart LR
    X["x"] -->|"inner function g<br/>rate: du/dx = 6x"| U["u = g(x) = 3x^2 + 1"]
    U -->|"outer function f<br/>rate: dy/du = 5u^4"| Y["y = f(u) = u^5"]
    Y -.->|"chain rule: multiply the rates<br/>dy/dx = (dy/du)(du/dx) = 5u^4 times 6x"| X
    subgraph AtXEquals1["Evaluated at x = 1"]
      N1["u = 3(1)+1 = 4"]
      N2["dy/du = 5 times 4^4 = 1280"]
      N3["du/dx = 6 times 1 = 6"]
      N4["dy/dx = 1280 times 6 = 7680"]
      N1 --> N2 --> N4
      N1 --> N3 --> N4
    end
```

**Diagram 3: The gradient-descent step sequence.** This is how the gradient gets used, and the loop every training run in this book executes.

```mermaid
flowchart TD
    S["Start at a point, e.g. (x, y) = (2, 3)"] --> P1["Compute partial derivative wrt x:<br/>df/dx = 2xy + 2 = 14"]
    S --> P2["Compute partial derivative wrt y:<br/>df/dy = x^2 + 6y = 22"]
    P1 --> G["Assemble the gradient vector<br/>grad f = [14, 22]"]
    P2 --> G
    G --> D["Negate it: steepest DESCENT direction is [-14, -22]"]
    D --> LR["Scale by a small learning rate alpha,<br/>e.g. alpha = 0.01 gives step [-0.14, -0.22]"]
    LR --> U["Update the point:<br/>(2, 3) becomes (1.86, 2.78)"]
    U --> C{"Is the gradient close to zero,<br/>or have we run enough steps?"}
    C -->|"no"| S
    C -->|"yes"| STOP["Stop: we are at or near a flat point,<br/>a candidate minimum"]
```

## From-Scratch Implementation

Two ideas are implemented here: **numerical differentiation** (approximating a derivative by literally evaluating the limit at a small but nonzero *h*) and a comparison against the **analytical derivative** we computed by hand. Numerical differentiation is slow and imprecise, so it is never used to train models — but it is the standard tool for *checking* that a hand-derived gradient is correct, a technique called gradient checking that you will use again in Part 4.

```python
"""Numerical vs analytical differentiation, in pure Python (math module only
for exp; no NumPy, no ML libraries)."""

from math import exp


# ---------------------------------------------------------------------------
# Numerical differentiation
# ---------------------------------------------------------------------------

def forward_difference(f, x, h=1e-5):
    """Direct translation of the limit definition, with h small but nonzero."""
    return (f(x + h) - f(x)) / h


def central_difference(f, x, h=1e-5):
    """Symmetric version: look h to the right AND h to the left.

    This is far more accurate than the forward difference for the same h,
    because the leading error terms on the two sides cancel. Use this one.
    """
    return (f(x + h) - f(x - h)) / (2 * h)


def numerical_gradient(f, point, h=1e-5):
    """Gradient of a multi-input function f(list_of_inputs) -> number.

    Nudges ONE coordinate at a time, holding all others fixed -- which is
    exactly the definition of a partial derivative.
    """
    grad = []
    for i in range(len(point)):
        forward = list(point)
        backward = list(point)
        forward[i] += h
        backward[i] -= h
        grad.append((f(forward) - f(backward)) / (2 * h))
    return grad


# ---------------------------------------------------------------------------
# Test functions, each paired with its hand-derived analytical derivative
# ---------------------------------------------------------------------------

def f_square(x):
    return x ** 2


def d_square(x):
    return 2 * x                       # derived by the limit definition


def f_poly(x):
    return 5 * x ** 4 - 3 * x ** 2 + 7


def d_poly(x):
    return 20 * x ** 3 - 6 * x         # power rule, term by term


def f_product(x):
    return (x ** 2 + 1) * (3 * x - 2)


def d_product(x):
    return 9 * x ** 2 - 4 * x + 3      # product rule


def f_chain(x):
    return (3 * x ** 2 + 1) ** 5


def d_chain(x):
    return 30 * x * (3 * x ** 2 + 1) ** 4   # chain rule


def sigmoid(x):
    return 1.0 / (1.0 + exp(-x))


def d_sigmoid(x):
    s = sigmoid(x)
    return s * (1 - s)                 # chain rule, simplified


def f_two_var(point):
    x, y = point
    return x ** 2 * y + 3 * y ** 2 + 2 * x


def grad_two_var(point):
    x, y = point
    return [2 * x * y + 2, x ** 2 + 6 * y]   # the two partial derivatives


if __name__ == "__main__":
    print("--- Watching the limit converge for f(x)=x^2 at x=3 ---")
    for h in [1.0, 0.1, 0.01, 0.001, 0.0001]:
        print(f"  h={h:<8} forward difference = {forward_difference(f_square, 3, h):.6f}")
    print(f"  analytical f'(3) = {d_square(3)}")

    print("\n--- Numerical vs analytical, central difference ---")
    checks = [
        ("x^2                 ", f_square, d_square, 3.0),
        ("5x^4 - 3x^2 + 7     ", f_poly, d_poly, 2.0),
        ("(x^2+1)(3x-2)       ", f_product, d_product, 2.0),
        ("(3x^2+1)^5          ", f_chain, d_chain, 1.0),
        ("sigmoid(x)          ", sigmoid, d_sigmoid, 0.0),
    ]
    for name, f, df, x in checks:
        numeric = central_difference(f, x)
        exact = df(x)
        print(f"  {name} at x={x}:  numeric={numeric:<14.6f} exact={exact:<14.6f} "
              f"abs error={abs(numeric - exact):.3e}")

    print("\n--- Gradient of f(x,y) = x^2*y + 3y^2 + 2x at (2, 3) ---")
    print("  numerical :", [round(g, 6) for g in numerical_gradient(f_two_var, [2.0, 3.0])])
    print("  analytical:", grad_two_var([2.0, 3.0]))

    magnitude = sum(g * g for g in grad_two_var([2.0, 3.0])) ** 0.5
    print(f"  gradient magnitude = {magnitude:.4f}   (steepest possible rate of increase)")
```

Expected output confirms every hand computation in this chapter: the forward differences march $7 \rightarrow  6.1 \rightarrow  6.01 \rightarrow  6.001 \rightarrow  6.0001$ toward 6; the central differences match `6`, `148`, `31`, `7680`, and `0.25` to roughly six decimal places; and both the numerical and analytical gradients at (2, 3) come out as `[14, 22]` with magnitude `26.0768`.

One caution about the step size *h*: making it smaller does *not* make the answer indefinitely better. Below roughly $h = 1e-8$, subtracting two nearly identical floating-point numbers destroys most of the significant digits, and the answer gets *worse*. $1e-5$ with the central difference is a good practical default.

## Library Implementation

Two libraries do this work in practice. **SymPy** performs *symbolic* differentiation — it manipulates the formula itself and hands you back an exact expression, just as you would on paper. **PyTorch** (and JAX, and TensorFlow) performs *automatic* differentiation — it records the operations you actually executed and applies the chain rule backward through that record, which is what makes training a billion-parameter network feasible.

```python
# pip install sympy
import sympy as sp

# --- Symbolic differentiation: exact formulas, like doing it by hand --------
x, y = sp.symbols("x y")

f1 = x ** 2
print(sp.diff(f1, x))                      # 2*x
print(sp.diff(f1, x).subs(x, 3))           # 6

f2 = 5 * x ** 4 - 3 * x ** 2 + 7
print(sp.diff(f2, x))                      # 20*x**3 - 6*x
print(sp.diff(f2, x).subs(x, 2))           # 148

f3 = (x ** 2 + 1) * (3 * x - 2)            # product rule
print(sp.expand(sp.diff(f3, x)))           # 9*x**2 - 4*x + 3
print(sp.diff(f3, x).subs(x, 2))           # 31

f4 = (3 * x ** 2 + 1) ** 5                 # chain rule
print(sp.factor(sp.diff(f4, x)))           # 30*x*(3*x**2 + 1)**4
print(sp.diff(f4, x).subs(x, 1))           # 7680

sig = 1 / (1 + sp.exp(-x))                 # sigmoid
# Use factor, not simplify: sp.simplify would return 1/(4*cosh(x/2)**2),
# which is correct but written with the hyperbolic cosine, a function this
# book never uses. factor keeps the answer in terms of exp alone.
print(sp.factor(sp.diff(sig, x)))          # exp(x)/(exp(x) + 1)**2  == s(1-s)
print(sp.diff(sig, x).subs(x, 0))          # 1/4

# --- Partial derivatives and the gradient ----------------------------------
g = x ** 2 * y + 3 * y ** 2 + 2 * x
print(sp.diff(g, x))                       # 2*x*y + 2
print(sp.diff(g, y))                       # x**2 + 6*y

grad = [sp.diff(g, v) for v in (x, y)]
at_point = {x: 2, y: 3}
print([expr.subs(at_point) for expr in grad])          # [14, 22]

# SymPy can also build the gradient directly:
print(sp.Matrix([g]).jacobian([x, y]).subs(at_point))  # Matrix([[14, 22]])


# --- Automatic differentiation with PyTorch (the ML workhorse) -------------
# pip install torch      (this is what Parts 4-6 use throughout)
import torch

# requires_grad=True tells PyTorch to record every operation on this tensor.
xt = torch.tensor(3.0, requires_grad=True)
yt = xt ** 2          # forward pass
yt.backward()         # backward pass: apply the chain rule
print(xt.grad)        # tensor(6.)   <- df/dx at x=3, matching our derivation

# Chain rule through a composition, no manual work required:
xt = torch.tensor(1.0, requires_grad=True)
out = (3 * xt ** 2 + 1) ** 5
out.backward()
print(xt.grad)        # tensor(7680.)

# A gradient over two variables at once -- this is what a real model does,
# except with millions of variables instead of two:
xv = torch.tensor(2.0, requires_grad=True)
yv = torch.tensor(3.0, requires_grad=True)
fv = xv ** 2 * yv + 3 * yv ** 2 + 2 * xv
fv.backward()
print(xv.grad, yv.grad)      # tensor(14.) tensor(22.)
```

The important conceptual point: **PyTorch is not doing anything this chapter did not cover.** `backward()` walks the recorded graph of operations from the output back to the inputs, multiplying local derivatives along the way — the chain rule, mechanized. When a gradient in your own model comes out `NaN` or zero, the debugging strategy is to reason about which local derivative in that chain went bad.

## Exercises

Do each on paper first, then check.

1. **Derivative from the limit definition.** Using the definition $f'(\mathbf{x}) = lim_{h\rightarrow 0} (f(\mathbf{x}+h) - f(\mathbf{x}))/h$, find the derivative of $f(\mathbf{x}) = 4x² - \mathbf{x}$, showing every step. Then evaluate it at $\mathbf{x} = 5$.

   **Answer.**
   **Step 1:** Substitute into the definition: $lim_{h\rightarrow 0} [ 4(\mathbf{x}+h)² - (\mathbf{x}+h) - (4x² - \mathbf{x}) ] / h$.
   **Step 2:** Expand $4(\mathbf{x}+h)² = 4(x² + 2xh + h²) = 4x² + 8xh + 4h²$.
   **Step 3:** The numerator becomes $4x² + 8xh + 4h² - \mathbf{x} - h - 4x² + \mathbf{x}$. The $4x^2$ terms cancel and the $\mathbf{x}$ terms cancel, leaving $8xh + 4h² - h$.
   **Step 4:** Factor out *h*: $h(8x + 4h - 1)$. Cancel with the denominator: $8x + 4h - 1$.
   **Step 5:** Let $h \rightarrow  0$: $f'(\mathbf{x}) = 8x - 1$.
   **Step 6:** At $\mathbf{x} = 5$: $f'(5) = 40 - 1$ = **39**. (Cross-check with the power rule: $d/dx[4x²] = 8x$ and $d/dx[-\mathbf{x}] = -1$ ✓.)

2. **Partial derivatives by hand.** For $f(\mathbf{x}, \mathbf{y}) = 3x²y³ - 4xy + 5y$, compute $\frac{\partial f}{\partial x}$ and $\frac{\partial f}{\partial y}$, then evaluate the gradient at the point $(\mathbf{x}, \mathbf{y}) = (1, 2)$. Which variable is the function more sensitive to there?

   **Answer.**
   **Step 1: ∂f/∂x, treating y as a constant.** The term $3x^2y^3$ is (constant $3y^3$) times $\mathbf{x}^2$, giving $6xy^3$. The term $-4xy$ is (constant $-4y$) times $\mathbf{x}$, giving $-4y$. The term `5y` has no *x*, giving `0`. So $\partial f/\partial \mathbf{x} = 6xy³ - 4y$.
   **Step 2: ∂f/∂y, treating x as a constant.** The term $3x^2y^3$ is (constant $3x^2$) times $\mathbf{y}^3$, giving $9x^2y^2$. The term $-4xy$ is (constant $-4x$) times $\mathbf{y}$, giving $-4x$. The term `5y` gives `5`. So $\partial f/\partial \mathbf{y} = 9x²y² - 4x + 5$.
   **Step 3: Evaluate ∂f/∂x at (1, 2).** $6(1)(8) - 4(2) = 48 - 8$ = **40**.
   **Step 4: Evaluate ∂f/∂y at (1, 2).** $9(1)(4) - 4(1) + 5 = 36 - 4 + 5$ = **37**.
   **Step 5:** So $\nabla f(1, 2) = [40, 37]$. The function is slightly *more* sensitive to *x* (rate 40) than to *y* (rate 37) at this point. Note that sensitivity is a property of the point, not the function overall — at a different point the ranking can flip.

3. **Chain rule by hand.** Differentiate $f(\mathbf{x}) = (2x³ - 5)⁴$ and evaluate at $\mathbf{x} = 2$. Then differentiate $g(\mathbf{x}) = e^(3x² )$ and evaluate at $\mathbf{x} = 0$.

   **Answer, part 1.**
   **Step 1:** Inner $\mathbf{u} = 2x³ - 5$, outer $f = u⁴$.
   **Step 2:** $df/du = 4u³$.
   **Step 3:** $du/dx = 6x²$.
   **Step 4:** Multiply and substitute back: $f'(\mathbf{x}) = 4(2x³ - 5)³ \cdot  6x² = 24x²(2x³ - 5)³$.
   **Step 5:** At $\mathbf{x} = 2$: the inner value is $2(8) - 5 = 11$, so $11³ = 1331$, and $24 \cdot  4 = 96$. Then $f'(2) = 96 \times  1331$ = **127,776**.

   **Answer, part 2.**
   **Step 1:** Inner $\mathbf{u} = 3x²$, outer $g = e^\mathbf{u}$.
   **Step 2:** $dg/du = e^\mathbf{u}$ (the exponential is its own derivative).
   **Step 3:** $du/dx = 6x$.
   **Step 4:** $g'(\mathbf{x}) = e^(3x²) \cdot  6x = 6x\cdot e^(3x²)$.
   **Step 5:** At $\mathbf{x} = 0$: $6(0)\cdot e^0 = 0 \times  1$ = **0**. That is correct and worth understanding: $e^(3x²)$ is symmetric around $\mathbf{x} = 0$ and bottoms out there, so it is momentarily flat — a slope of exactly 0 at a minimum.

4. **Conceptual: why the gradient, not just any downhill direction?** A colleague proposes training a model by picking, at each step, whichever *single* parameter has the largest partial derivative and updating only that one. Explain, using the directional-derivative argument from this chapter, why moving along the full negative gradient reduces the loss faster. Use the point `(2, 3)` with $\nabla f = [14, 22]$ as your concrete example.

   **Answer.** The rate of change when stepping one unit in a direction **d** (with $||d||₂ = 1$) is the directional derivative $\nabla f \cdot  d$. The colleague's proposal picks $d = [0, 1]$ — pure *y* movement, since 22 is the larger partial — giving a rate of $14(0) + 22(1) = 22$. The full-gradient direction is the unit vector $[14, 22]/26.08 \approx  [0.5368, 0.8435]$, giving a rate of $14(0.5368) + 22(0.8435) \approx  26.08$. So for the same distance travelled, the full gradient buys 26.08 units of improvement versus 22 — about 19% more here, and the gap widens as the number of parameters grows, because single-coordinate steps throw away the contribution of every other coordinate. Formally, $\nabla f \cdot  d = ||\nabla f|| cos \theta $ is maximized only when **d** is exactly aligned with $\nabla f$; any other choice has $cos \theta  < 1$ and is strictly worse. This is also why a model with a million parameters is trained by updating all million simultaneously rather than one at a time.

5. **Coding exercise: gradient checking.** Implement a function $gradient_{check}(f, analytical_{grad}, point, tol=1e-6)$ that compares a hand-written analytical gradient against a central-difference numerical gradient and returns `True` only if every component agrees within `tol` (use *relative* error, so the check works for both tiny and huge gradients). Then use it to catch a deliberately buggy gradient for $f(\mathbf{x}, \mathbf{y}) = x²y + 3y² + 2x$ in which the $+2$ term was forgotten.

   **Answer.**

   ```python
   def numerical_gradient(f, point, h=1e-5):
       grad = []
       for i in range(len(point)):
           fwd, bwd = list(point), list(point)
           fwd[i] += h
           bwd[i] -= h
           grad.append((f(fwd) - f(bwd)) / (2 * h))
       return grad


   def gradient_check(f, analytical_grad, point, tol=1e-6):
       numeric = numerical_gradient(f, point)
       exact = analytical_grad(point)
       ok = True
       for i, (n, e) in enumerate(zip(numeric, exact)):
           # Relative error, with a floor in the denominator so that a pair
           # of near-zero values does not blow the ratio up.
           rel = abs(n - e) / max(1.0, abs(n) + abs(e))
           status = "OK  " if rel < tol else "FAIL"
           print(f"  component {i}: numeric={n:.8f} analytical={e:.8f} rel_err={rel:.2e} {status}")
           if rel >= tol:
               ok = False
       return ok


   def f(point):
       x, y = point
       return x ** 2 * y + 3 * y ** 2 + 2 * x

   def good_grad(point):
       x, y = point
       return [2 * x * y + 2, x ** 2 + 6 * y]

   def buggy_grad(point):          # the "+ 2" was forgotten
       x, y = point
       return [2 * x * y, x ** 2 + 6 * y]

   print("correct gradient:", gradient_check(f, good_grad, [2.0, 3.0]))
   print("buggy gradient:  ", gradient_check(f, buggy_grad, [2.0, 3.0]))
   ```

   Output: the correct gradient reports $numeric=14.0000, analytical=14.0000$ and $numeric=22.0000, analytical=22.0000$, both OK, returning `True`. The buggy version reports component 0 as $numeric=14.0000, analytical=12.0000$, a relative error of about $7.7e-2$, far above the tolerance — `FAIL`, returning `False`. Note that the *second* component still passes, which is the practical value of checking component-wise: it localizes the bug to the term involving *x*. This exact technique is how you validate hand-derived backpropagation code in Part 4.

6. **Conceptual: the sigmoid and vanishing gradients.** Using $\sigma '(\mathbf{x}) = \sigma (\mathbf{x})(1 - \sigma (\mathbf{x}))$, compute the sigmoid's derivative at $\mathbf{x} = 0$, $\mathbf{x} = 4$, and $\mathbf{x} = 8$ (use $\sigma (4) \approx  0.982$ and $\sigma (8) \approx  0.99966$). Then explain what happens to the product of ten such derivatives chained together at $\mathbf{x} = 8$, and why that motivated replacing sigmoid with ReLU in deep networks.

   **Answer.**
   **Step 1:** At $\mathbf{x} = 0$: $\sigma  = 0.5$, so $\sigma ' = 0.5 \times  0.5$ = **0.25** — the maximum possible value of the sigmoid's derivative.
   **Step 2:** At $\mathbf{x} = 4$: $\sigma ' = 0.982 \times  0.018$ = **0.0177**.
   **Step 3:** At $\mathbf{x} = 8$: $\sigma ' = 0.99966 \times  0.00034$ ≈ **0.00034**.
   **Step 4:** By the chain rule, a gradient passing back through ten stacked sigmoid layers gets multiplied by one such factor per layer. At $\mathbf{x} = 8$ that is $0.00034¹⁰ \approx  2 \times  10⁻³⁵$ — numerically indistinguishable from zero in 32-bit floating point.
   **Step 5:** A gradient of zero means the parameter update is zero, so early layers stop learning entirely no matter how wrong they are. This is the **vanishing gradient problem**. ReLU (`max(0, x)`) has derivative exactly 1 whenever its input is positive, so chaining ten of them multiplies the gradient by $1¹⁰ = 1$ — the signal passes through undiminished. That single derivative fact is the main reason deep networks switched to ReLU, and you will see it again in Part 4.

## Key Takeaways

- The **derivative** $f'(\mathbf{x}) = lim_{h\rightarrow 0} (f(\mathbf{x}+h) - f(\mathbf{x}))/h$ is the instantaneous rate of change of *f* at *x* — the slope of the line tangent to the curve there.
- The **power rule** $d/dx \mathbf{x}^n = n \mathbf{x}^(n-1)$, together with the constant, constant-multiple, and sum rules, handles most polynomials without ever returning to the limit definition.
- The **product rule** is $(uv)' = \mathbf{u}'\mathbf{v} + uv'$ — the product changes both because *u* changed and because *v* changed, so you add both contributions.
- The **chain rule** $dy/dx = (dy/du)(du/dx)$ says rates multiply along a chain. It is the single most important rule in this book; backpropagation is nothing but the chain rule applied layer by layer.
- The sigmoid's derivative simplifies to $\sigma '(\mathbf{x}) = \sigma (\mathbf{x})(1 - \sigma (\mathbf{x}))$, peaks at 0.25, and collapses toward 0 in both tails — the origin of the vanishing gradient problem.
- A **partial derivative** $\frac{\partial f}{\partial x}$ is the ordinary derivative taken while every other variable is held fixed; mechanically, treat the others as constants.
- The **gradient** $\nabla f = [\partial f/\partial x₁, ..., \partial f/\partial xₙ]$ collects all partials into one vector. It is evaluated at a point and changes from point to point.
- The gradient points in the direction of **steepest ascent**, and its L2 norm is that steepest rate; $-\nabla f$ is therefore the direction of steepest descent, which is what every training algorithm follows. Moving perpendicular to the gradient changes the function's value not at all.
- **Numerical differentiation** (central differences) is too slow and imprecise for training, but is the standard way to *verify* a hand-derived gradient. Use $h \approx  1e-5$; smaller is not better, because floating-point cancellation takes over.

## Further Reading

- **James Stewart, *Calculus: Early Transcendentals*** — the standard first-year text. Chapters 2-3 cover limits and the differentiation rules derived here, including the fully rigorous proof of the chain rule; Chapter 14 covers partial derivatives, gradients, and the directional derivative theorem stated (but not proved) above.
- **MIT OpenCourseWare 18.01 (*Single Variable Calculus*) and 18.02 (*Multivariable Calculus*)** — free lecture videos and problem sets covering exactly this material, with 18.02's gradient and directional-derivative lectures directly extending this chapter.
- **3Blue1Brown, *Essence of Calculus*** — an animated series that builds visual intuition for the derivative, the chain rule, and why $e^\mathbf{x}$ is its own derivative.
- **Goodfellow, Bengio, and Courville, *Deep Learning*, Chapter 6.5 ("Back-Propagation and Other Differentiation Algorithms")** — shows the chain rule scaled up to full computational graphs, which is the direct bridge from this chapter to Part 4.
- **The PyTorch autograd tutorial** (`pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html`) — a hands-on walkthrough of how $requires_{grad}$ and `.backward()` implement this chapter's chain rule on real tensors.

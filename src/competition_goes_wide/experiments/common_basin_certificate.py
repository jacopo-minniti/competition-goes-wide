"""Certify entry into the common-loss convergence basin from scale 0.34."""

from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from itertools import product
from math import factorial


# The error enclosure compounds a conservative Lipschitz bound over 500 steps.
PRECISION = 900
DOWN = Context(prec=PRECISION, rounding=ROUND_FLOOR)
UP = Context(prec=PRECISION, rounding=ROUND_CEILING)


class Interval:
    def __init__(self, lo, hi=None):
        self.lo = Decimal(lo)
        self.hi = self.lo if hi is None else Decimal(hi)

    def __add__(self, other):
        return Interval(DOWN.add(self.lo, other.lo), UP.add(self.hi, other.hi))

    def __neg__(self):
        return Interval(self.hi.copy_negate(), self.lo.copy_negate())

    def __sub__(self, other):
        return self + -other

    def __mul__(self, other):
        endpoints = list(product((self.lo, self.hi), (other.lo, other.hi)))
        lower = min(DOWN.multiply(a, b) for a, b in endpoints)
        upper = max(UP.multiply(a, b) for a, b in endpoints)
        return Interval(lower, upper)

    def __truediv__(self, other):
        if other.lo <= 0 <= other.hi:
            raise ArithmeticError("interval divisor contains zero")
        return self * Interval(DOWN.divide(Decimal(1), other.hi), UP.divide(Decimal(1), other.lo))

    def positive_power(self, exponent):
        lo = hi = Decimal(1)
        base_lo, base_hi = max(Decimal(0), self.lo), max(Decimal(0), self.hi)
        for _ in range(exponent):
            lo = DOWN.multiply(lo, base_lo)
            hi = UP.multiply(hi, base_hi)
        return Interval(lo, hi)

    def midpoint_and_error(self):
        with localcontext(Context(prec=PRECISION)):
            midpoint = (self.lo + self.hi) / 2
        return Interval(midpoint), max(UP.subtract(midpoint, self.lo), UP.subtract(self.hi, midpoint))


ZERO, ONE, HALF = Interval(0), Interval(1), Interval("0.5")


def isum(items):
    return sum(items, start=ZERO)


def positive_moment(offset, coeffs, power):
    """Integrate a positive-part power over an independent unit box."""
    active = [c for c in coeffs if c.lo != 0 or c.hi != 0]
    degree = power + len(active)
    terms = ZERO
    divisor = Interval(factorial(degree) // factorial(power))
    for c in active:
        divisor = divisor * c
    for bits in product((False, True), repeat=len(active)):
        term = (offset + isum(c for c, keep in zip(active, bits) if keep)).positive_power(degree)
        terms = terms - term if (len(active) - sum(bits)) % 2 else terms + term
    return terms / divisor


def box_moments(offset, coeffs):
    """Return E[s+], E[U_j s+] and E[s+^2] for s = offset + c.U."""
    lower = offset + isum(Interval(min(c.lo, 0), min(c.hi, 0)) for c in coeffs)
    upper = offset + isum(Interval(max(c.lo, 0), max(c.hi, 0)) for c in coeffs)
    if upper.hi <= 0:
        return ZERO, [ZERO] * len(coeffs), ZERO
    if lower.lo >= 0:
        mean = offset + HALF * isum(coeffs)
        variances = [c * c / Interval(12) for c in coeffs]
        return mean, [HALF * mean + c / Interval(12) for c in coeffs], mean * mean + isum(variances)
    weight = positive_moment(offset, coeffs, 1)
    square = positive_moment(offset, coeffs, 2)
    joint = []
    for j, c in enumerate(coeffs):
        if c.lo == c.hi == 0:
            joint.append(HALF * weight)
        else:
            end = positive_moment(offset + c, coeffs[:j] + coeffs[j + 1:], 2)
            joint.append((end - square) / (Interval(2) * c))
    return weight, joint, square


def gram(weights):
    h = len(weights)
    return [[isum(row[i] * row[j] for row in weights) for j in range(h)] for i in range(h)]


def population_update(weights, bias, rates, absence_masks):
    """Exact population step at a point with positive scores on present rows."""
    h = len(rates)
    G = gram(weights)
    mean = [Interval("0.75") * p for p in rates]
    variance = [Interval(7) * p / Interval(12) - m * m for p, m in zip(rates, mean)]
    E = [[G[i][j] - Interval(int(i == j)) for j in range(h)] for i in range(h)]
    d = [isum(c * m for c, m in zip(row, mean)) + b for row, b in zip(E, bias)]
    A = [
        [(variance[i] + variance[j]) * E[i][j] + mean[i] * d[j] + d[i] * mean[j] for j in range(h)]
        for i in range(h)
    ]
    # Affine residual loss before deleting the negative absent predictions.
    loss = isum(d[i] * d[i] + isum(E[i][j] * E[i][j] * variance[j] for j in range(h)) for i in range(h))
    for i, events in enumerate(absence_masks):
        for indices, mass in events:
            coeffs = [-HALF * G[i][j] for j in indices]
            moment, joint, square = box_moments(-bias[i] + isum(coeffs), coeffs)
            if moment.lo == moment.hi == 0:
                continue
            d[i] = d[i] + mass * moment
            loss = loss - mass * square
            for j, value in zip(indices, joint):
                correction = mass * HALF * (moment + value)
                A[i][j] = A[i][j] + correction
                A[j][i] = A[j][i] + correction
    step = Interval("0.12")
    new_weights = [
        [weights[i][j] - step * isum(weights[i][k] * A[k][j] for k in range(h)) for j in range(h)]
        for i in range(h)
    ]
    new_bias = [b - step * r for b, r in zip(bias, d)]
    return new_weights, new_bias, loss, G


def certify() -> dict:
    rates = [Interval(p) for p in ("0.52", "0.75", "0.30", "0.10")]
    h = len(rates)
    events = []
    for i in range(h):
        other = [j for j in range(h) if j != i]
        masks = []
        for flags in product((False, True), repeat=len(other)):
            mass = ONE - rates[i]
            for j, present in zip(other, flags):
                mass *= rates[j] if present else ONE - rates[j]
            masks.append(([j for j, present in zip(other, flags) if present], mass))
        events.append(masks)
    weights = [[Interval("0.34") if i == j else ZERO for j in range(h)] for i in range(h)]
    bias = [ZERO] * h
    error = Decimal(0)
    min_margin = Decimal(1)
    min_column_sum = Decimal(1)
    max_gram_bound = Decimal(0)
    for t in range(501):
        next_weights, next_bias, loss, G = population_update(weights, bias, rates, events)
        # Certified compact region and positive targets, including the accumulated state error.
        reference_norm = max(isum(Interval(max(x.lo.copy_abs(), x.hi.copy_abs())) for x in row).hi for row in G)
        reference_bias = isum(x * x for x in bias).hi
        if reference_norm > Decimal("3.8") or reference_bias > Decimal(".99") or error >= Decimal("1e-20"):
            raise ArithmeticError(f"compactness enclosure failed at step {t}")
        max_gram_bound = max(max_gram_bound, UP.add(reference_norm, UP.multiply(Decimal(4), error)))
        column_sum = min(isum(row[j] for row in weights).lo for j in range(h))
        min_column_sum = min(min_column_sum, DOWN.subtract(column_sum, UP.multiply(Decimal(2), error)))
        margin = min(
            (bias[i] + HALF * G[i][i] + isum(Interval(min(0, G[i][j].lo)) for j in range(h) if j != i)).lo
            for i in range(h)
        )
        min_margin = min(min_margin, DOWN.subtract(margin, UP.multiply(Decimal(10), error)))
        if min_margin <= Decimal(".01"):
            raise ArithmeticError(f"present-gate enclosure failed at step {t}")
        if t == 500:
            loss_upper = UP.add(loss.hi, UP.multiply(Decimal(300), error))
            if loss_upper >= Decimal("3.9e-8"):
                raise ArithmeticError("terminal loss enclosure exceeded the basin threshold")
            return {
                "steps": t,
                "loss_upper": str(UP.quantize(loss_upper, Decimal("1e-16"))),
                "minimum_present_margin": str(DOWN.quantize(min_margin, Decimal("1e-10"))),
                "minimum_column_sum": str(DOWN.quantize(min_column_sum, Decimal("1e-10"))),
                "gram_operator_upper": str(UP.quantize(max_gram_bound, Decimal("1e-10"))),
                "state_error_upper": str(UP.quantize(error, Decimal("1e-100"))),
            }
        weights = []
        local_error = Decimal(0)
        for row in next_weights:
            points = []
            for value in row:
                point, radius = value.midpoint_and_error()
                points.append(point)
                local_error = UP.add(local_error, radius)
            weights.append(points)
        bias = []
        for value in next_bias:
            point, radius = value.midpoint_and_error()
            bias.append(point)
            local_error = UP.add(local_error, radius)
        error = UP.add(UP.multiply(Decimal(32), error), local_error)
    raise AssertionError("certificate did not reach its target")


if __name__ == "__main__":
    print(certify())

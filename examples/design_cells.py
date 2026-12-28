"""Six cells for one request with each of the four methods. All of them are called in the same way."""
from invcells import Request, Rules, preset

request = Request(k11=0.45, k22=0.25, vf=(None, 0.6), C11=(0.25, None))  # equal, equal, at most, at least
for name in ("library", "foam", "generator", "generator_disc"):
    method = preset(name)
    r = method.design(request, calls=9, candidates=6, rules=Rules())
    best = r.error.argmin()
    print(f"{method.label}: errors {[round(e, 3) for e in r.error.sort().values.tolist()]}")
    print("  best cell:", {n: round(v, 3) for n, v in zip(request.names, r.values[best].tolist())})

"""Trusted callbacks for the Python API and lossroute run."""


def weighted(values, batch):
    terms = [
        (value, batch.weights[i])
        for i, row in enumerate(values)
        for j, value in enumerate(row)
        if batch.mask[i][j]
    ]
    denom = sum(w for _, w in terms)
    return sum(value * w for value, w in terms) / denom if denom else 0.0


def torch_mean(values, weights, valid):
    return (values * valid * weights[:, None]).sum() / valid.sum().clamp_min(1)


def torch_wrong_axis(values, weights, valid):
    return (values * valid * weights).sum() / valid.sum().clamp_min(1)

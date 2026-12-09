# Default model, training, loss and Gaussian-mixture settings.

import argparse
import copy
import math

K = 2200
MIN_MODES = 4
# Zero-based, stop-exclusive coefficient ranges; these are not SPANGY bands.
REPORT_BANDS = ((0, 20), (20, 100), (100, 300), (300, 600), (600, 1000), (1000, 1600), (1600, 2200))

PRIOR_OPTIONS = dict(
    sampling_method="gmm",
    covariance_type="full",
    gmm_components=4,
    gmm_iters=150,
    posterior_draws=6,
    gmm_shrinkage=0.10,
    gmm_floor=0.0001,
)


def valid_modes(modes):
    # Three decreasing pooling levels need at least four input modes.
    return type(modes) is int and modes >= MIN_MODES


def report_bands(modes):
    # End the final nonempty range at the selected mode count.
    check(valid_modes(modes), f"Use an integer mode count of at least {MIN_MODES}.")
    starts = [lo for lo, _ in REPORT_BANDS if lo < modes]
    return tuple(zip(starts, starts[1:] + [modes]))


def pooling_lengths(modes):
    # Preserve the original ratios and keep small networks strictly decreasing.
    check(valid_modes(modes), f"Use an integer mode count of at least {MIN_MODES}.")
    lengths, previous = [], modes
    for index, length in enumerate((1650, 1200, 893)):
        previous = max(3 - index, min(previous - 1, round(length * modes / K)))
        lengths.append(previous)
    return lengths


def defaults(modes=K):
    # Each run gets its own copy, including the nested lists and dictionaries.
    bands = report_bands(modes)
    return dict(
        architecture=dict(
            modes=modes,
            latent_dim=240,
            channels=[16, 24, 36],
            pooled_lengths=pooling_lengths(modes),
        ),
        training=dict(
            seed=2032,
            batch_size=64,
            learning_rate=0.00035,
            weight_decay=0.0005,
            grad_clip=3.0,
            epochs=220,
            min_lr=0.000001,
            validation_mc=1,
            train_faces=2048,
            validation_faces=4096,
            periodic_epochs=[120, 160, 190, 220],
            lr_schedule="cosine",
            selection="regularized_score",
        ),
        loss=dict(
            report_weights=[8.0, 18.0, 22.0, 20.0, 30.0, 56.0, 76.0][:len(bands)],
            beta=0.0004,
            area_weight=7.5,
        ),
        prior=dict(PRIOR_OPTIONS),
    )


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Numbers(argparse.Action):
    def __init__(self, *args, cast, **kwargs):
        self.cast = cast
        super().__init__(*args, **kwargs)

    def __call__(self, parser, namespace, value, option_string=None):
        # Accept lists such as --channels 16,24,36.
        try:
            numbers = [self.cast(part.strip()) for part in value.split(",")]
        except ValueError as exc:
            raise argparse.ArgumentError(self, "Use comma-separated numbers.") from exc
        setattr(namespace, self.dest, numbers)


def add_config_arguments(parser):
    for group, values in defaults().items():
        section = parser.add_argument_group(group)
        for key, value in values.items():
            if key == "sampling_method":
                continue
            names = ["--" + key.replace("_", "-")]
            if key == "learning_rate":
                names.append("--lr")
            options = dict(dest=group + "__" + key, default=argparse.SUPPRESS)
            if isinstance(value, list):
                section.add_argument(*names, action=Numbers, cast=type(value[0]), **options)
            elif key in ("covariance_type", "lr_schedule", "selection"):
                section.add_argument(*names, choices=(value,), **options)
            else:
                section.add_argument(*names, type=type(value), **options)


def configuration(args, stored=None, modes=None):
    # Saved settings must agree with any options supplied for regeneration.
    config = copy.deepcopy(stored) if stored is not None else defaults(K if modes is None else modes)
    config["architecture"].setdefault("modes", K)
    config.setdefault("prior", dict(PRIOR_OPTIONS))
    config["training"].setdefault("lr_schedule", "cosine")
    config["training"].setdefault("selection", "regularized_score")
    for group, values in config.items():
        for key in values:
            field = group + "__" + key
            if hasattr(args, field):
                value = getattr(args, field)
                check(
                    stored is None or value == values[key],
                    f"Changed {key}; use the saved value for this run.",
                )
                values[key] = value
    check(
        modes is None or config["architecture"]["modes"] == modes,
        "The requested mode count must match the reference basis.",
    )
    validate(config)
    return config


def validate(config):
    architecture, training, loss, prior = (
        config[k] for k in ("architecture", "training", "loss", "prior")
    )
    for group in config.values():
        for key, value in group.items():
            numbers = value if isinstance(value, list) else [value]
            check(
                all(math.isfinite(v) for v in numbers if isinstance(v, (int, float))),
                f"Nonfinite {key}.",
            )
    channels = architecture["channels"]
    modes = architecture.get("modes", K)
    bands = report_bands(modes)
    lengths = [modes, *architecture["pooled_lengths"]]
    check(
        len(channels) == len(lengths) - 1 and len(channels) > 0,
        "Each CNN level needs a channel count and pooling length.",
    )
    check(
        all(type(v) is int and v > 0 for v in channels + lengths + [architecture["latent_dim"]]),
        "CNN sizes must be positive integers.",
    )
    check(all(a > b for a, b in zip(lengths, lengths[1:])), "Pooling lengths must decrease.")
    check(
        len(loss["report_weights"]) == len(bands) and min(loss["report_weights"]) > 0,
        f"Use {len(bands)} positive coefficient-band weights for {modes} modes.",
    )
    check(loss["beta"] >= 0 and loss["area_weight"] >= 0, "Loss weights must be nonnegative.")
    check(
        training["batch_size"] >= 2 and training["epochs"] >= 1 and training["seed"] >= 0,
        "Invalid batch size, epoch count or seed.",
    )
    check(
        min(training["validation_mc"], training["train_faces"], training["validation_faces"]) >= 1,
        "Validation samples and sampled face counts must be positive.",
    )
    check(
        training["lr_schedule"] == "cosine" and training["selection"] == "regularized_score",
        "Use the cosine scheduler and regularized validation score.",
    )
    check(
        0 < training["min_lr"] <= training["learning_rate"]
        and training["weight_decay"] >= 0
        and training["grad_clip"] > 0,
        "Invalid optimizer settings.",
    )
    check(
        all(type(e) is int and e > 0 for e in training["periodic_epochs"]),
        "Invalid checkpoint epochs.",
    )
    check(
        prior["sampling_method"] == "gmm" and prior["covariance_type"] == "full",
        "This runner uses the full-covariance GMM.",
    )
    check(
        min(prior["gmm_components"], prior["gmm_iters"], prior["posterior_draws"]) >= 1
        and 0 <= prior["gmm_shrinkage"] <= 1
        and prior["gmm_floor"] > 0,
        "Invalid GMM settings.",
    )

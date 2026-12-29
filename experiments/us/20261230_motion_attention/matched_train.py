"""Train the same networks once with only the joint sampling law changed."""

import fit_motion as fit
from matched_field import BASE, fit_source, gaussian_training


if __name__ == "__main__":
    # Process-local binding reuses exactly the optimizer and resume implementation.
    parent = fit.source()
    fit.source = lambda: fit_source(parent)
    fit.OUT = BASE
    fit.training_cases = gaussian_training
    fit.main()

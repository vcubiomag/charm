def spherical_registration(m2m, hemi):
    # Imported here to keep torch out of the process of the pipeline
    from threadpoolctl import threadpool_limits

    from charm.surface import registration

    # The conjugate gradient solves make thousands of small dot products, which OpenBLAS spreads over a thread per
    # core. With both hemispheres side by side, that made the registrations five times slower.
    with threadpool_limits(1, user_api="blas"):
        registration.spherical_registration(m2m, hemi)

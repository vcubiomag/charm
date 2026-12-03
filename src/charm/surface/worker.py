def spherical_registration(m2m, hemi):
    # Imported here to keep torch out of the process of the pipeline
    from charm.surface import registration

    registration.spherical_registration(m2m, hemi)

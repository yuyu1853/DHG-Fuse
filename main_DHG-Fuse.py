

from external_validation import run_and_print
from train_test import train_test


if __name__ == "__main__":
    # Input settings
    data_folder = "COADREAD"       # BRCA / COADREAD / STAD / UCEC
    data_source = "original"       # original / independent
    checkpoint = "1"               # Saved three-omics run for original data
    testonly = True
    lr_e = 5e-4
    num_epoch = 500
    seed = 20261130

    num_class_map = {
        "BRCA": 5,
        "COADREAD": 4,
        "STAD": 4,
        "UCEC": 3,
    }
    if data_source == "original":
        train_test(
            data_folder=data_folder,
            view_list=[1, 2, 3],
            num_class=num_class_map[data_folder],
            lr_e=lr_e,
            testonly=testonly,
            num_epoch=num_epoch,
            checkpoint=checkpoint,
        )
    elif data_source == "independent":
        if not testonly:
            raise ValueError("Independent cohorts support testonly=True only")
        run_and_print(data_folder, seed)
    else:
        raise ValueError("data_source must be 'original' or 'independent'")




from train_test import train_test


if __name__ == "__main__":
    data_folder = "BRCA"      # Change dataset
    testonly =True
    view_list = [1, 2, 3]
    lr_e = 5e-4
    num_epoch = 500
    num_class_map = {
        "BRCA": 5,
        "COADREAD": 4,
        "STAD": 4,
        "UCEC": 3,
    }
    num_class = num_class_map[data_folder]

    train_test(
            data_folder=data_folder,
            view_list=view_list,
            num_class=num_class,
            lr_e=lr_e,
            testonly=testonly,
            num_epoch=num_epoch

        )


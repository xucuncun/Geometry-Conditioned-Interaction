import argparse


def get_parser():
    parser = argparse.ArgumentParser(description="LAVT training and testing")
    parser.add_argument(
        "--amsgrad",
        action="store_true",
        help="if true, set amsgrad to True in an Adam or AdamW optimizer.",
    )
    parser.add_argument("-b", "--batch-size", default=1, type=int)
    parser.add_argument("--bert_tokenizer", default="bert-base-uncased", help="BERT tokenizer")
    parser.add_argument("--ck_bert", default="bert-base-uncased", help="pre-trained BERT weights")
    parser.add_argument("--dataset", default="iSAID")
    parser.add_argument("--train_data", default="RRSIS-D", help="choose iSAID, RISBench, RRSIS-D")
    parser.add_argument(
        "--ddp_trained_weights",
        action="store_true",
        help="Only needed when testing; whether the weights to be loaded are from a DDP-trained model",
    )
    parser.add_argument("--device", default="cuda:0", help="device")
    parser.add_argument("--fusion_drop", default=0.0, type=float, help="dropout rate for PWAMs")
    parser.add_argument("-is", "--img_size", default=1024, type=int, help="input image size")
    parser.add_argument("-local", "--local-rank", type=int, help="local rank for DistributedDataParallel")
    parser.add_argument("--lr", default=0.00001, type=float, help="the initial learning rate")
    parser.add_argument(
        "--mha",
        default="",
        help=(
            "If specified, should be in the format of a-b-c-d, e.g., 4-4-4-4, "
            "where a, b, c, and d refer to the numbers of heads in stage-1, "
            "stage-2, stage-3, and stage-4 PWAMs"
        ),
    )
    parser.add_argument("--model", default="test")
    parser.add_argument("--model_id", default="test")
    parser.add_argument(
        "--unfreeze-image-encoder-trunk-blocks-norm",
        action="store_true",
        help=(
            "For GCI TTA, keep image_encoder frozen except "
            "image_encoder.trunk.blocks.*.norm* affine parameters."
        ),
    )
    parser.add_argument("--output-dir", default="./checkpoints/", help="path where to save checkpoint weights")
    parser.add_argument("--pin_mem", action="store_true", help="If true, pin memory when using the data loader.")
    parser.add_argument(
        "--pretrained_swin_weights",
        default="./pretrained_weights/swin_base_patch4_window12_384_22k.pth",
        help="path to pre-trained Swin backbone weights",
    )
    parser.add_argument("--print-freq", default=100, type=int, help="print frequency")
    parser.add_argument("--refer_data_root", default="./refer/data/", help="REFER dataset root directory")
    parser.add_argument("--resume", default="", help="resume from checkpoint")
    parser.add_argument("--split", default="test", help="only used when testing")
    parser.add_argument("--splitBy", default="unc", help="change to umd or google when the dataset is G-Ref (RefCOCOg)")
    parser.add_argument(
        "--swin_type",
        default="base",
        help="tiny, small, base, or large variants of the Swin Transformer",
    )
    parser.add_argument(
        "--wd",
        "--weight-decay",
        default=1e-2,
        type=float,
        metavar="W",
        help="weight decay",
        dest="weight_decay",
    )
    parser.add_argument(
        "--window12",
        action="store_true",
        help=(
            "Only needed when testing; when training, window size is inferred from the pre-trained "
            "weights file name (containing 'window12'). Initialize Swin with window size 12 instead of 7."
        ),
    )
    parser.add_argument("-j", "--workers", default=0, type=int, metavar="N", help="number of data loading workers")
    return parser


if __name__ == "__main__":
    parser = get_parser()
    args_dict = parser.parse_args()

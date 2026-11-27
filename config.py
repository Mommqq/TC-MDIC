class TCMDICConfig:
    blip_model = "Salesforce/blip2-opt-2.7b-coco"
    max_number_tokens = 32

    target_rate = 0.0937
    target_rate_cor = 0.2031

    rate_cfg_cor = {
        0.2031: (64, 8192),
        0.1875: (64, 4096),
        0.1719: (64, 2048),
        0.1563: (64, 1024),
        0.1406: (64, 512),
        0.1250: (64, 256),
        0.0937: (64, 64),
        0.0507: (32, 8196),
        0.0313: (32, 256),
        0.0098: (16, 1024),
        0.0024: (8, 1024),
        0.0019: (8, 256),
    }

    rate_cfg = {
        0.2031: (64, 8196),
        0.1875: (64, 4096),
        0.1719: (64, 2048),
        0.1563: (64, 1024),
        0.1406: (64, 512),
        0.1250: (64, 256),
        0.0937: (64, 64),
        0.0507: (32, 8196),
        0.0313: (32, 256),
        0.0098: (16, 1024),
        0.0024: (8, 1024),
        0.0019: (8, 256),
    }

    prediction_type = "v_prediction"
    guidance_scale = 3.0
    cond_drop_prob = 0.1
    num_inference_steps = 10
    random_seed = 42

    rate_loss_weight = 10.0
    mask_loss_weight = 0.1
    state_loss_weight = 1.0
    match_loss_weight = 1.0
    support_class_weight = 4.0

    reliability_threshold = 0.75
    unknown_usage = 0.25
    side_key_threshold = 0.5
    rdvq_temperature = 0.1

    mask_tau_init = 5.0
    mask_tau_min = 0.5
    mask_tau_decay = 0.99
    mask_threshold = 0.9

    backbone_lr = 1e-6
    controller_lr = 1e-5

    kitti_vocab = [
        "car", "cars", "tree", "bus", "road", "truck", "person",
        "bike", "van", "street", "highway", "path", "side", "sign",
    ]
    kitti_vocab_15 = [
        "car", "cars", "tree", "trees", "bus", "road", "truck", "person",
        "bike", "van", "street", "highway", "path", "side", "sign",
    ]
    cityscapes_vocab = [
        "car", "cars", "trees", "bus", "person", "bike", "street",
        "bike", "buildings", "people", "building", "side", "sides",
    ]

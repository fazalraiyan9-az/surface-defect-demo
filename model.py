import segmentation_models_pytorch as smp

def build_deeplab():
    return smp.DeepLabV3Plus(encoder_name="resnet34", encoder_weights=None,
                             in_channels=1, classes=4, activation=None)

def build_unet():
    return smp.Unet(encoder_name="tu-efficientnet_b0", encoder_weights=None,
                    in_channels=1, classes=4, activation=None)

import torch, sys
sys.path.insert(0, ".")
from src.models import Generator, PatchDiscriminator

def test_generator_4x():
    gen = Generator(num_blocks=2).eval()
    with torch.no_grad():
        out = gen(torch.randn(1, 3, 32, 32))
    assert out.shape == (1, 3, 128, 128)
    assert out.min() >= -1 and out.max() <= 1

def test_discriminator_patch():
    disc = PatchDiscriminator().eval()
    with torch.no_grad():
        out = disc(torch.randn(1, 3, 128, 128))
    assert out.shape[1] == 1 and out.shape[2] > 1  # patch map, not scalar

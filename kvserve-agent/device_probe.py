"""Short FP8 encode/decode probes, isolated from model startup."""

import torch

from hook.kvs_wire import check, decode, encode


def main():
    for i in range(8):
        with torch.cuda.device(i):
            check(
                torch.cuda.mem_get_info()[0] > 0.95 * torch.cuda.mem_get_info()[1],
                f"device {i} has insufficient free memory",
            )
            for width, axis, n in [
                (192, "channel", 576),
                (192, "row", 4096),
                (256, "row", 512),
            ]:
                x = (
                    torch.randn(n, width, device="cuda")
                    .clamp_(-10, 10)
                    .to(torch.float8_e4m3fn)
                    .view(torch.uint8)
                )
                for bits in (0, 1, 2, 3, 4):
                    packet = encode(x, bits, axis, 1.0)
                    got = decode(packet)
                    check(
                        torch.equal(got.cpu(), decode(packet.cpu()))
                        and got.shape == x.shape,
                        "invalid packet",
                    )
                    err = (
                        (
                            got.view(torch.float8_e4m3fn).float()
                            - x.view(torch.float8_e4m3fn).float()
                        )
                        .square()
                        .mean()
                    )
                    check(float(err) < 0.50, "FP8 reconstruction failed")
            print("FP8 packet probe OK", i, torch.cuda.get_device_name(i), flush=True)


if __name__ == "__main__":
    main()


import numpy as np


def generate_bits(num_bits):
    return np.random.randint(0, 2, num_bits)


def bpsk_modulate(bits):
    return 2 * bits - 1


def bpsk_demodulate(symbols):
    return (np.real(symbols) > 0).astype(int)


def qpsk_modulate(bits):
    if len(bits) % 2 != 0:
        raise ValueError("QPSK requires an even number of bits.")

    bit_pairs = bits.reshape(-1, 2)

    symbols = (
        (1 - 2 * bit_pairs[:, 0]) +
        1j * (1 - 2 * bit_pairs[:, 1])
    ) / np.sqrt(2)

    return symbols


def qpsk_demodulate(symbols):
    recovered_bits = np.column_stack((
        (np.real(symbols) < 0).astype(int),
        (np.imag(symbols) < 0).astype(int)
    ))

    return recovered_bits.flatten()


import numpy as np


def zf_equalize(received_symbols, channel_response):
    """
    Apply Zero-Forcing frequency-domain equalization.
    """

    if np.any(np.abs(channel_response) < 1e-12):
        raise ValueError("Channel response contains a zero or near-zero value.")

    return received_symbols / channel_response


def calculate_ber(transmitted_bits, received_bits):
    """Calculate Bit Error Rate."""

    if len(transmitted_bits) != len(received_bits):
        raise ValueError("Bit arrays must have equal lengths.")

    errors = np.sum(transmitted_bits != received_bits)

    ber = errors / len(transmitted_bits)

    return ber, errors


def recover_bpsk(received_symbols):
    """Demodulate BPSK symbols."""

    return (np.real(received_symbols) > 0).astype(int)


def recover_qpsk(received_symbols):
    """Demodulate QPSK symbols."""

    bits = np.column_stack((
        (np.real(received_symbols) < 0).astype(int),
        (np.imag(received_symbols) < 0).astype(int)
    ))

    return bits.flatten()

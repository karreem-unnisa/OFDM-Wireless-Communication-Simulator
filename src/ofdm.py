
import numpy as np


def ofdm_transmitter(symbols, num_subcarriers=64, cp_length=16):
    """
    Convert frequency-domain symbols into OFDM time-domain blocks
    and insert a cyclic prefix.
    """

    if not 0 <= cp_length <= num_subcarriers:
        raise ValueError("Invalid cyclic prefix length")

    symbols = np.asarray(symbols)

    # Convert 1D input into OFDM blocks
    if symbols.ndim == 1:
        if len(symbols) % num_subcarriers != 0:
            raise ValueError(
                "Symbol count must be divisible by num_subcarriers"
            )
        symbols = symbols.reshape(-1, num_subcarriers)

    if symbols.ndim != 2 or symbols.shape[1] != num_subcarriers:
        raise ValueError("Input must contain complete OFDM blocks")

    time_domain = np.fft.ifft(symbols, axis=1)

    if cp_length == 0:
        cyclic_prefix = time_domain[:, :0]
    else:
        cyclic_prefix = time_domain[:, -cp_length:]

    return np.concatenate((cyclic_prefix, time_domain), axis=1)


def remove_cyclic_prefix(received_signal, cp_length=16):
    """Remove the cyclic prefix from received OFDM blocks."""

    if not 0 <= cp_length <= received_signal.shape[1]:
        raise ValueError("Invalid cyclic prefix length")

    if cp_length == 0:
        return received_signal

    return received_signal[:, cp_length:]


def ofdm_receiver(received_signal, cp_length=16):
    """Remove CP and convert received blocks into frequency domain."""

    signal_without_cp = remove_cyclic_prefix(
        received_signal,
        cp_length
    )

    return np.fft.fft(signal_without_cp, axis=1)

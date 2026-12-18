
import numpy as np


def awgn_channel(signal, snr_db):
    """
    Add complex AWGN noise to a signal.
    SNR is measured relative to average signal power.
    """

    signal_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10)

    noise_power = signal_power / snr_linear

    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(*signal.shape)
        + 1j * np.random.randn(*signal.shape)
    )

    return signal + noise


def multipath_channel(signal, channel_taps=None):
    """
    Simulate multipath propagation using convolution.
    """

    if channel_taps is None:
        channel_taps = np.array([
            0.9,
            0.3 + 0.2j,
            0.1 - 0.1j
        ])

    channel_taps = np.asarray(channel_taps, dtype=complex)

    channel_taps = channel_taps / np.sqrt(
        np.sum(np.abs(channel_taps) ** 2)
    )

    output = np.array([
        np.convolve(block, channel_taps)[:len(block)]
        for block in signal
    ])

    return output


def channel_frequency_response(channel_taps, num_subcarriers=64):
    """Calculate the frequency response of a channel."""

    return np.fft.fft(channel_taps, num_subcarriers)


def continuous_multipath_channel(signal_blocks, channel_taps):
    """
    Apply multipath convolution continuously across OFDM blocks.

    This preserves channel memory between consecutive OFDM blocks,
    allowing the CP experiment to measure inter-symbol interference.
    """
    signal_stream = signal_blocks.reshape(-1)

    received_stream = np.convolve(
        signal_stream,
        channel_taps,
        mode="full"
    )[:len(signal_stream)]

    return received_stream.reshape(signal_blocks.shape)


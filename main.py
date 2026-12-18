
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc
from scipy.stats import beta

from src.modulation import (
    generate_bits,
    bpsk_modulate,
    bpsk_demodulate,
    qpsk_modulate,
    qpsk_demodulate
)



from src.ofdm import (
    ofdm_transmitter,
    ofdm_receiver
)

from src.channel import (
    multipath_channel,
    channel_frequency_response,
    continuous_multipath_channel
)

from src.receiver import (
    zf_equalize,
    calculate_ber,
    recover_bpsk
)

N = 64
CP = 16

NUM_BLOCKS = 1000
NUM_RUNS = 10

SNR_VALUES = np.arange(0, 16, 2)

MULTIPATH_SNR_VALUES = np.arange(0, 16, 2)
MULTIPATH_RUNS = 10

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)



def simulate_ber_bpsk(snr_db):

    total_errors = 0
    total_bits = 0

    for _ in range(NUM_RUNS):

        bits = generate_bits(NUM_BLOCKS * N)
        symbols = bpsk_modulate(bits)

        transmitted = ofdm_transmitter(
            symbols,
            num_subcarriers=N,
            cp_length=CP
        )

        snr_linear = 10 ** (snr_db / 10)
        noise_variance = 1 / (N * snr_linear)

        noise = np.sqrt(noise_variance / 2) * (
            np.random.randn(*transmitted.shape)
            + 1j * np.random.randn(*transmitted.shape)
        )

        received = transmitted + noise

        recovered_symbols = ofdm_receiver(
            received,
            cp_length=CP
        )

        recovered_bits = bpsk_demodulate(
            recovered_symbols.flatten()
        )

        _, errors = calculate_ber(
            bits,
            recovered_bits
        )

        total_errors += errors
        total_bits += len(bits)

    ber = total_errors / total_bits

    return ber, total_errors



def simulate_ber_qpsk(snr_db):

    total_errors = 0
    total_bits = 0

    for _ in range(NUM_RUNS):

        bits = generate_bits(NUM_BLOCKS * N * 2)
        symbols = qpsk_modulate(bits)

        transmitted = ofdm_transmitter(
            symbols,
            num_subcarriers=N,
            cp_length=CP
        )

        snr_linear = 10 ** (snr_db / 10)
        noise_variance = 1 / (2 * N * snr_linear)

        noise = np.sqrt(noise_variance / 2) * (
            np.random.randn(*transmitted.shape)
            + 1j * np.random.randn(*transmitted.shape)
        )

        received = transmitted + noise

        recovered_symbols = ofdm_receiver(
            received,
            cp_length=CP
        )

        recovered_bits = qpsk_demodulate(
            recovered_symbols.flatten()
        )

        _, errors = calculate_ber(
            bits,
            recovered_bits
        )

        total_errors += errors
        total_bits += len(bits)

    ber = total_errors / total_bits

    return ber, total_errors



def theoretical_bpsk_ber(snr_values):

    snr_linear = 10 ** (snr_values / 10)

    return 0.5 * erfc(np.sqrt(snr_linear))



def calculate_ber_confidence_interval(
    errors,
    total_bits,
    confidence=0.95
):

    alpha = 1 - confidence

    if total_bits <= 0:
        raise ValueError("Total bits must be positive.")

    if errors < 0 or errors > total_bits:
        raise ValueError("Invalid number of errors.")

    if errors == 0:
        lower = 0.0
    else:
        lower = beta.ppf(
            alpha / 2,
            errors,
            total_bits - errors + 1
        )

    if errors == total_bits:
        upper = 1.0
    else:
        upper = beta.ppf(
            1 - alpha / 2,
            errors + 1,
            total_bits - errors
        )

    return lower, upper



def save_ber_results_csv(
    snr_values,
    bpsk_results,
    qpsk_results,
    bpsk_errors,
    qpsk_errors,
    bpsk_ci_results,
    qpsk_ci_results
):

    csv_path = RESULTS_DIR / "ber_confidence_results.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "SNR_dB",
            "Modulation",
            "Total_Bits",
            "Bit_Errors",
            "BER",
            "CI_95_Lower",
            "CI_95_Upper"
        ])

        for i, snr in enumerate(snr_values):

            writer.writerow([
                snr,
                "BPSK",
                NUM_RUNS * NUM_BLOCKS * N,
                bpsk_errors[i],
                bpsk_results[i],
                bpsk_ci_results[i][0],
                bpsk_ci_results[i][1]
            ])

            writer.writerow([
                snr,
                "QPSK",
                NUM_RUNS * NUM_BLOCKS * N * 2,
                qpsk_errors[i],
                qpsk_results[i],
                qpsk_ci_results[i][0],
                qpsk_ci_results[i][1]
            ])

    print(
        f"\nBER results saved to: {csv_path.resolve()}"
    )



def simulate_multipath_ber(snr_db):

    total_errors_before = 0
    total_errors_after = 0
    total_bits = 0

    taps = np.array([
        0.9,
        0.3 + 0.2j,
        0.1 - 0.1j
    ], dtype=complex)

    taps /= np.sqrt(np.sum(np.abs(taps) ** 2))

    H = channel_frequency_response(taps, N)

    equalized = None

    for _ in range(MULTIPATH_RUNS):

        bits = generate_bits(NUM_BLOCKS * N)
        symbols = bpsk_modulate(bits)

        transmitted = ofdm_transmitter(
            symbols,
            num_subcarriers=N,
            cp_length=CP
        )

        channel_output = multipath_channel(
            transmitted,
            taps
        )

        signal_power = np.mean(
            np.abs(channel_output) ** 2
        )

        noise_power = signal_power / (
            10 ** (snr_db / 10)
        )

        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*channel_output.shape)
            + 1j * np.random.randn(*channel_output.shape)
        )

        received = channel_output + noise

        received_frequency = ofdm_receiver(
            received,
            cp_length=CP
        )

        bits_before = recover_bpsk(
            received_frequency.flatten()
        )

        _, errors_before = calculate_ber(
            bits,
            bits_before
        )


        equalized = zf_equalize(
            received_frequency,
            H[np.newaxis, :]
        )

        bits_after = recover_bpsk(
            equalized.flatten()
        )

        _, errors_after = calculate_ber(
            bits,
            bits_after
        )

        total_errors_before += errors_before
        total_errors_after += errors_after

        total_bits += len(bits)

    ber_before = total_errors_before / total_bits
    ber_after = total_errors_after / total_bits

    return (
        ber_before,
        ber_after,
        total_errors_before,
        total_errors_after,
        taps,
        H,
        equalized
    )



CP_VALUES = [0, 1, 2, 4, 8, 16, 32]
CP_EXPERIMENT_SNR = 10
CP_EXPERIMENT_RUNS = 30
CP_VALIDATION_BLOCKS = 2000


def simulate_cp_experiment(cp_length):

    total_errors = 0
    total_bits = 0

    taps = np.array([
        0.9,
        0.3 + 0.2j,
        0.1 - 0.1j
    ], dtype=complex)

    taps /= np.sqrt(np.sum(np.abs(taps) ** 2))

    H = channel_frequency_response(taps, N)

    for _ in range(CP_EXPERIMENT_RUNS):

        bits = generate_bits(NUM_BLOCKS * N)
        symbols = bpsk_modulate(bits).reshape(NUM_BLOCKS, N)

        transmitted = ofdm_transmitter(
            symbols,
            num_subcarriers=N,
            cp_length=cp_length
        )

        channel_output = continuous_multipath_channel(
            transmitted,
            taps
        )

        snr_linear = 10 ** (CP_EXPERIMENT_SNR / 10)
        noise_variance = 1 / (N * snr_linear)

        noise = np.sqrt(noise_variance / 2) * (
            np.random.randn(*channel_output.shape)
            + 1j * np.random.randn(*channel_output.shape)
        )

        received = channel_output + noise

        received_frequency = ofdm_receiver(
            received,
            cp_length=cp_length
        )

        equalized = zf_equalize(
            received_frequency,
            H[np.newaxis, :]
        )

        recovered_bits = recover_bpsk(equalized.flatten())

        _, errors = calculate_ber(bits, recovered_bits)

        total_errors += errors
        total_bits += len(bits)

    ber = total_errors / total_bits

    efficiency = N / (N + cp_length) * 100

    return ber, total_errors, total_bits, efficiency




def simulate_cp_noiseless(cp_length, bits):
    """Validate CP protection without AWGN using BER and EVM."""
    taps = np.array([
        0.9,
        0.3 + 0.2j,
        0.1 - 0.1j
    ], dtype=complex)

    taps /= np.sqrt(np.sum(np.abs(taps) ** 2))
    H = channel_frequency_response(taps, N)

    symbols = bpsk_modulate(bits).reshape(-1, N)

    transmitted = ofdm_transmitter(
        symbols,
        num_subcarriers=N,
        cp_length=cp_length
    )

    channel_output = continuous_multipath_channel(
        transmitted,
        taps
    )

    received_frequency = ofdm_receiver(
        channel_output,
        cp_length=cp_length
    )

    equalized = zf_equalize(
        received_frequency,
        H[np.newaxis, :]
    )

    recovered_bits = recover_bpsk(equalized.flatten())
    _, errors = calculate_ber(bits, recovered_bits)

    error_vector = equalized - symbols
    reference_power = np.mean(np.abs(symbols) ** 2)
    evm_rms_percent = (
        np.sqrt(np.mean(np.abs(error_vector) ** 2) / reference_power)
        * 100
    )
    max_symbol_error = np.max(np.abs(error_vector))

    return (
        errors,
        len(bits),
        errors / len(bits),
        evm_rms_percent,
        max_symbol_error
    )


def save_cp_noiseless_results(validation_results):
    csv_path = RESULTS_DIR / "cp_noiseless_validation.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "CP_Length",
            "Total_Bits",
            "Bit_Errors",
            "BER",
            "RMS_EVM_Percent",
            "Max_Symbol_Error"
        ])
        writer.writerows(validation_results)

    print(f"Noiseless CP validation saved to: {csv_path.resolve()}")


def save_cp_results_csv(cp_results):

    csv_path = RESULTS_DIR / "cp_length_results.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "CP_Length",
            "SNR_dB",
            "Total_Bits",
            "Bit_Errors",
            "BER",
            "CI_95_Lower",
            "CI_95_Upper",
            "CP_Efficiency_Percent"
        ])

        for cp, ber, errors, total_bits, efficiency, ci in cp_results:

            writer.writerow([
                cp,
                CP_EXPERIMENT_SNR,
                total_bits,
                errors,
                ber,
                ci[0],
                ci[1],
                efficiency
            ])

    print(f"CP experiment results saved to: {csv_path.resolve()}")



def save_cp_plot(cp_results):

    cp_lengths = [row[0] for row in cp_results]
    ber_values = [row[1] for row in cp_results]

    valid = np.array(ber_values) > 0

    plt.figure(figsize=(9, 6))

    plt.semilogy(
        np.array(cp_lengths)[valid],
        np.array(ber_values)[valid],
        "o-",
        label="BER after ZF equalization"
    )

    plt.axvline(
        x=2,
        linestyle="--",
        label="Minimum sufficient CP (2 samples)"
    )

    plt.xlabel("Cyclic Prefix Length (samples)")
    plt.ylabel("Bit Error Rate")
    plt.title(f"Effect of Cyclic Prefix Length on BER ({CP_EXPERIMENT_SNR} dB)")

    plt.xticks(CP_VALUES)
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "cp_length_ber_comparison.png",
        dpi=300
    )

    plt.close()



def save_multipath_results_csv(
    snr_values,
    ber_before,
    ber_after,
    errors_before,
    errors_after
):

    csv_path = RESULTS_DIR / "multipath_ber_results.csv"

    total_bits = MULTIPATH_RUNS * NUM_BLOCKS * N

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "SNR_dB",
            "Total_Bits",
            "Errors_Before_ZF",
            "BER_Before_ZF",
            "Errors_After_ZF",
            "BER_After_ZF"
        ])

        for i, snr in enumerate(snr_values):

            writer.writerow([
                snr,
                total_bits,
                errors_before[i],
                ber_before[i],
                errors_after[i],
                ber_after[i]
            ])

    print(
        f"Multipath results saved to: {csv_path.resolve()}"
    )



def save_ber_plot(
    snr,
    ber,
    ci_results,
    filename,
    label,
    title
):

    ber = np.asarray(ber)
    ci_results = np.asarray(ci_results)

    lower = ci_results[:, 0]
    upper = ci_results[:, 1]

    valid = ber > 0

    plt.figure(figsize=(9, 6))

    plt.errorbar(
        snr[valid],
        ber[valid],
        yerr=[
            ber[valid] - lower[valid],
            upper[valid] - ber[valid]
        ],
        fmt="o-",
        capsize=4,
        label=label
    )

    plt.yscale("log")
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Bit Error Rate")
    plt.title(title)

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300
    )

    plt.close()



def main():

    np.random.seed(42)

    print("\nOFDM WIRELESS COMMUNICATION SIMULATOR")
    print("=" * 45)

    bpsk_results = []
    qpsk_results = []

    bpsk_error_results = []
    qpsk_error_results = []

    bpsk_ci_results = []
    qpsk_ci_results = []

    

    print("\n1. Running BPSK and QPSK BER simulations")
    print(f"Independent runs per SNR: {NUM_RUNS}")

    for snr in SNR_VALUES:

        bpsk_ber, bpsk_errors = simulate_ber_bpsk(snr)
        qpsk_ber, qpsk_errors = simulate_ber_qpsk(snr)

        bpsk_total_bits = NUM_RUNS * NUM_BLOCKS * N
        qpsk_total_bits = NUM_RUNS * NUM_BLOCKS * N * 2

        bpsk_ci = calculate_ber_confidence_interval(
            bpsk_errors,
            bpsk_total_bits
        )

        qpsk_ci = calculate_ber_confidence_interval(
            qpsk_errors,
            qpsk_total_bits
        )

        bpsk_results.append(bpsk_ber)
        qpsk_results.append(qpsk_ber)

        bpsk_error_results.append(bpsk_errors)
        qpsk_error_results.append(qpsk_errors)

        bpsk_ci_results.append(bpsk_ci)
        qpsk_ci_results.append(qpsk_ci)

        print(
            f"SNR: {snr:2d} dB | "
            f"BPSK: {bpsk_ber:.6f} "
            f"95% CI: [{bpsk_ci[0]:.6f}, {bpsk_ci[1]:.6f}] | "
            f"QPSK: {qpsk_ber:.6f} "
            f"95% CI: [{qpsk_ci[0]:.6f}, {qpsk_ci[1]:.6f}]"
        )


    save_ber_results_csv(
        SNR_VALUES,
        bpsk_results,
        qpsk_results,
        bpsk_error_results,
        qpsk_error_results,
        bpsk_ci_results,
        qpsk_ci_results
    )


    save_ber_plot(
        SNR_VALUES,
        bpsk_results,
        bpsk_ci_results,
        "bpsk_ber.png",
        "Simulated BPSK",
        "OFDM BPSK BER vs Eb/N0"
    )


    save_ber_plot(
        SNR_VALUES,
        qpsk_results,
        qpsk_ci_results,
        "qpsk_ber.png",
        "Simulated QPSK",
        "OFDM QPSK BER vs Eb/N0"
    )


    plt.figure(figsize=(9, 6))

    for values, label, marker in [
        (bpsk_results, "BPSK", "o"),
        (qpsk_results, "QPSK", "s")
    ]:

        values = np.asarray(values)
        valid = values > 0

        plt.semilogy(
            SNR_VALUES[valid],
            values[valid],
            marker + "-",
            label=label
        )

    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("BER")
    plt.title("BPSK vs QPSK OFDM Performance")

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "bpsk_qpsk_comparison.png",
        dpi=300
    )

    plt.close()


    theoretical = theoretical_bpsk_ber(SNR_VALUES)

    simulated = np.asarray(bpsk_results)
    valid = simulated > 0

    plt.figure(figsize=(9, 6))

    plt.semilogy(
        SNR_VALUES[valid],
        simulated[valid],
        "o-",
        label="Simulated OFDM BPSK"
    )

    plt.semilogy(
        SNR_VALUES,
        theoretical,
        "s--",
        label="Theoretical BPSK"
    )

    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("BER")
    plt.title("Simulated vs Theoretical BPSK")

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "theoretical_comparison.png",
        dpi=300
    )

    plt.close()


    print("\n2. Running multipath channel experiments")
    print(f"Independent runs per SNR: {MULTIPATH_RUNS}")

    multipath_before_results = []
    multipath_after_results = []

    multipath_before_errors = []
    multipath_after_errors = []

    taps = None
    H = None
    equalized = None

    for snr in MULTIPATH_SNR_VALUES:

        (
            ber_before,
            ber_after,
            errors_before,
            errors_after,
            current_taps,
            current_H,
            current_equalized
        ) = simulate_multipath_ber(snr)

        multipath_before_results.append(ber_before)
        multipath_after_results.append(ber_after)

        multipath_before_errors.append(errors_before)
        multipath_after_errors.append(errors_after)

        taps = current_taps
        H = current_H

        if snr == 10:
            equalized = current_equalized

        print(
            f"SNR: {snr:2d} dB | "
            f"Before ZF: {ber_before:.6f} "
            f"({errors_before} errors) | "
            f"After ZF: {ber_after:.6f} "
            f"({errors_after} errors)"
        )


    save_multipath_results_csv(
        MULTIPATH_SNR_VALUES,
        multipath_before_results,
        multipath_after_results,
        multipath_before_errors,
        multipath_after_errors
    )


    plt.figure(figsize=(9, 6))

    before = np.asarray(multipath_before_results)
    after = np.asarray(multipath_after_results)

    valid_before = before > 0
    valid_after = after > 0

    plt.semilogy(
        MULTIPATH_SNR_VALUES[valid_before],
        before[valid_before],
        "o-",
        label="Before ZF"
    )

    plt.semilogy(
        MULTIPATH_SNR_VALUES[valid_after],
        after[valid_after],
        "s-",
        label="After ZF"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate")
    plt.title("Multipath BER Before and After ZF Equalization")

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "multipath_ber_vs_snr.png",
        dpi=300
    )

    plt.close()


    plt.figure(figsize=(8, 5))

    plt.stem(
        np.arange(len(taps)),
        np.abs(taps)
    )

    plt.title("Multipath Channel Impulse Response")
    plt.xlabel("Delay Tap")
    plt.ylabel("Magnitude")

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "multipath_response.png",
        dpi=300
    )

    plt.close()


    plt.figure(figsize=(9, 5))

    plt.plot(
        np.abs(H),
        marker="o"
    )

    plt.title("Multipath Channel Frequency Response")
    plt.xlabel("Subcarrier Index")
    plt.ylabel("Magnitude")

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "channel_frequency_response.png",
        dpi=300
    )

    plt.close()


    plt.figure(figsize=(6, 6))

    plt.scatter(
        equalized.real.flatten(),
        equalized.imag.flatten(),
        s=8,
        alpha=0.4
    )

    plt.axhline(0, color="black", linewidth=0.7)
    plt.axvline(0, color="black", linewidth=0.7)

    plt.title("BPSK Constellation After ZF Equalization")
    plt.xlabel("In-phase")
    plt.ylabel("Quadrature")

    plt.grid(True)
    plt.axis("equal")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "equalized_constellation.png",
        dpi=300
    )

    plt.close()


    improvement = []

    for before, after in zip(
        multipath_before_results,
        multipath_after_results
    ):

        if before > 0:
            improvement.append(
                ((before - after) / before) * 100
            )
        else:
            improvement.append(np.nan)

    plt.figure(figsize=(9, 5))

    plt.plot(
        MULTIPATH_SNR_VALUES,
        improvement,
        "o-"
    )

    plt.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("BER Reduction (%)")
    plt.title("ZF Equalization: Relative BER Reduction")

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "zf_ber_improvement.png",
        dpi=300
    )

    plt.close()



    print("\n3. Running cyclic prefix length experiments")
    print(f"SNR: {CP_EXPERIMENT_SNR} dB")
    print(f"Independent runs per CP length: {CP_EXPERIMENT_RUNS}")

    print("\n3A. Running noiseless CP validation")
    validation_bits = generate_bits(CP_VALIDATION_BLOCKS * N)
    noiseless_results = []

    for cp in CP_VALUES:
        (
            errors,
            total_bits,
            ber,
            evm_rms_percent,
            max_symbol_error
        ) = simulate_cp_noiseless(cp, validation_bits)

        noiseless_results.append((
            cp,
            total_bits,
            errors,
            ber,
            evm_rms_percent,
            max_symbol_error
        ))

        print(
            f"CP: {cp:2d} | "
            f"Noiseless BER: {ber:.8f} | "
            f"RMS EVM: {evm_rms_percent:.8e}% | "
            f"Max symbol error: {max_symbol_error:.8e}"
        )

    save_cp_noiseless_results(noiseless_results)

    
    print("\n3B. Running noisy CP BER experiments")

    cp_results = []

    for cp in CP_VALUES:
        ber, errors, total_bits, efficiency = simulate_cp_experiment(cp)

        ci = calculate_ber_confidence_interval(
            errors,
            total_bits
        )

        cp_results.append((
            cp,
            ber,
            errors,
            total_bits,
            efficiency,
            ci
        ))

        print(
            f"CP: {cp:2d} | "
            f"BER: {ber:.6f} | "
            f"95% CI: [{ci[0]:.6f}, {ci[1]:.6f}] | "
            f"Errors: {errors} | "
            f"Efficiency: {efficiency:.2f}%"
        )

    save_cp_results_csv(cp_results)

    save_cp_plot([
        (row[0], row[1], row[2], row[3], row[4])
        for row in cp_results
    ])

   

    print("\n4. Simulation completed!")

    print(f"Graphs saved in: {RESULTS_DIR.resolve()}")

    print("\nAll experiments finished successfully.")


if __name__ == "__main__":
    main()

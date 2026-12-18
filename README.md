# OFDM Wireless Communication Simulator

A Python-based simulation of an Orthogonal Frequency Division Multiplexing (OFDM) wireless communication system. The project explores digital modulation, channel noise, multipath propagation, frequency-domain equalisation, and cyclic prefix performance through numerical experiments and interactive visualisations.

## Project Overview

This project implements an OFDM transmitter and receiver and evaluates their performance under different communication channel conditions.

The simulator focuses on understanding how modulation schemes, signal-to-noise ratio (SNR), multipath propagation, and cyclic prefix (CP) length affect bit error rate (BER) and transmission efficiency.

It includes a standalone simulation script and an interactive Jupyter Notebook for exploring the results.

## Key Features

- BPSK and QPSK digital modulation and demodulation.
- OFDM transmission and reception using IFFT and FFT.
- Additive White Gaussian Noise (AWGN) channel simulation.
- Multipath channel modelling.
- Frequency-domain Zero-Forcing (ZF) equalisation.
- BER evaluation across different SNR values.
- Theoretical and simulated BPSK BER comparison.
- 95% confidence intervals for BER estimates.
- Cyclic prefix length analysis.
- Noiseless validation using RMS Error Vector Magnitude (EVM).
- Interactive constellation and cyclic prefix visualisations.

## Technologies Used

- Python
- NumPy
- SciPy
- Matplotlib
- Jupyter Notebook
- ipywidgets

## Project Structure

```text
OFDM Wireless Communication Simulator/
│
├── main.py
├── README.md
├── requirements.txt
│
├── src/
│   ├── __init__.py
│   ├── modulation.py
│   ├── ofdm.py
│   ├── channel.py
│   └── receiver.py
│
├── notebooks/
│   └── OFDM_Simulator.ipynb
│
└── results/
    ├── ber_confidence_results.csv
    ├── multipath_ber_results.csv
    ├── cp_length_results.csv
    ├── cp_noiseless_validation.csv
    └── simulation graphs
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/karreem-unnisa/OFDM-Wireless-Communication-Simulator.git
cd OFDM-Wireless-Communication-Simulator
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Simulation

Run the complete set of experiments:

```bash
python main.py
```

The script executes the BER, multipath, and cyclic prefix experiments and saves the generated CSV files and graphs in the `results/` directory.

## Interactive Notebook

Open `notebooks/OFDM_Simulator.ipynb` in VS Code with the Python and Jupyter extensions installed, or launch it using Jupyter Notebook.

The notebook provides interactive experiments for:

- Comparing BPSK and QPSK performance.
- Exploring received signal constellations at different SNR levels.
- Investigating cyclic prefix length and its effect on BER.
- Comparing cyclic prefix efficiency across different configurations.

## Experimental Configuration

| Parameter | Value |
|---|---:|
| OFDM subcarriers | 64 |
| Default cyclic prefix length | 16 |
| SNR range | 0–14 dB |
| SNR increment | 2 dB |
| Independent BER runs | 10 |
| CP experiment runs | 30 |
| CP lengths tested | 0, 1, 2, 4, 8, 16, 32 |

## Experimental Results

### 1. BPSK and QPSK BER Performance

The simulated BER decreases as SNR increases for both modulation schemes.

At 0 dB, the measured BER was approximately 0.0785 for BPSK and 0.0787 for QPSK. At 8 dB, it decreased to approximately 0.00019 and 0.00021, respectively.

### 2. Multipath Channel and ZF Equalisation

The multipath experiment demonstrates the effect of frequency-selective channel distortion and evaluates frequency-domain Zero-Forcing equalisation.

At 10 dB SNR:

| Measurement | BER |
|---|---:|
| Before ZF equalisation | 0.003100 |
| After ZF equalisation | 0.002344 |

The results show a reduction in measured BER after equalisation under the simulated channel conditions.

### 3. Cyclic Prefix Validation

The noiseless cyclic prefix experiment evaluates the effect of CP length on signal reconstruction.

For the simulated three-tap channel:

| CP length | RMS EVM |
|---:|---:|
| 0 | 9.68% |
| 1 | 3.12% |
| 2 | Approximately 0% |
| 4 | Approximately 0% |
| 8 | Approximately 0% |
| 16 | Approximately 0% |
| 32 | Approximately 0% |

A CP length of at least two samples was sufficient to eliminate the observed distortion under the simulated ideal conditions.

### 4. Cyclic Prefix Efficiency

The CP efficiency is calculated as:

\[
\eta = \frac{N}{N+N_{CP}}\times 100
\]

where \(N\) is the number of OFDM subcarriers and \(N_{CP}\) is the cyclic prefix length.

Increasing the cyclic prefix length reduces the proportion of transmitted samples carrying useful OFDM data.

## Important Implementation Notes

- The main multipath BER experiment applies convolution independently to each OFDM block.
- The cyclic prefix experiment uses continuous convolution across consecutive OFDM blocks to preserve channel memory.
- The ZF equaliser assumes perfect channel frequency response knowledge.
- BER confidence intervals are calculated using the Clopper-Pearson method.
- The noisy cyclic prefix experiment does not establish a statistically significant BER improvement for longer CP lengths because the measured confidence intervals overlap.

## Limitations

- Channel estimation is assumed to be perfect for ZF equalisation.
- Synchronisation errors and carrier frequency offsets are not modelled.
- The simulator does not include pilot-based channel estimation.
- The current experiments use simplified channel models rather than measured real-world wireless channel data.

## Future Improvements

- Implement pilot-based channel estimation.
- Explore MMSE equalisation.
- Investigate carrier frequency offset and timing synchronisation.
- Extend the simulator to higher-order modulation schemes.
- Evaluate performance under additional fading channel models.

## Learning Outcomes

This project explores practical digital communication concepts through implementation and simulation, including OFDM signal processing, modulation, multipath channel effects, equalisation, BER analysis, and cyclic prefix design.

It connects theoretical communication concepts with numerical experiments and interactive visualisation.
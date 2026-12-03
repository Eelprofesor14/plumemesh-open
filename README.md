# PlumeMesh-Open

**Sub-USD 34/Node Solar LoRaWAN Array & Python Inverse Gaussian Plume Solver for Fugitive Municipal Landfill Methane ($\text{CH}_4$) & Fence-Line $\text{H}_2\text{S}$ Monitoring**

📄 **[Read the Full 4-Page Technical Dossier (PDF)](docs/PlumeMesh_Open_Technical_Dossier_Santiago_Zazo.pdf)**

---

## Why PlumeMesh-Open?

Municipal solid waste landfills account for roughly 11% of global anthropogenic methane emissions, yet mid-sized landfills lack affordable continuous leak localization:
- **Satellites** generally detect super-emitters (>100–500 kg $\text{CH}_4$/h), missing 5–25 kg/h cap fissures and failing gas wells.
- **Commercial OGI cameras** cost USD 80,000–120,000 per inspection campaign.
- **Standalone low-cost MOX sensors** (e.g., Figaro TGS2611-E00) suffer from +14 to +22 ppm diurnal temperature/humidity baseline drift that completely buries real 5–20 ppm outdoor plumes.

**PlumeMesh-Open** solves MOX drift in software without calibration gas cylinders by combining a 6-node solar LoRaWAN perimeter ring (`USD 33.80/node`, `USD 235` full 6-node + wind-mast pilot) with two coupled algorithms:
1. **Upwind-Gated Differential Self-Referencing Drift Canceler:** Identifies strictly upwind nodes at every 10-minute wind-vector timestep and subtracts their median baseline from downwind nodes.
2. **2D Rotating-Frame Inverse-Plume Localization Solver:** Coarse-to-fine Pasquill-Gifford (Briggs) Gaussian inversion jointly solving for hidden fissure coordinates $(\hat{x}_0, \hat{y}_0)$ and emission flux $\hat{Q}$ ($\text{kg CH}_4/\text{h}$).

---

## Verified Simulation Results (`plumemesh_sim.py`, `seed=20261203`)

12-hour shifting-wind field (72 ten-minute steps, 190° wind sweep, true cap fissure at `(142.0, 168.0) m` emitting `14.5 kg CH4/h` under realistic +14 to +22 ppm diurnal MOX drift):

| Metric | Uncalibrated MOX | PlumeMesh-Open |
| --- | ---: | ---: |
| **Estimated Fissure $(x, y)$** | — | `(142.0, 167.5) m` |
| **Localization Error** | `4.03 m` | **`0.5 m`** |
| **Estimated Emission Flux** | `48.44 kg/h` (`234.05%` err) | **`15.43 kg/h`** (**`6.43%` err**) |
| **Baseline Drift RMSE** | `16.75 ppm` | **`0.84 ppm`** (**`-94.97%`**) |
| **Annualized Climate Impact (GWP20=80)** | N/A | **`135.2 tCH4/yr` (`10,815 tCO2e/yr`)** |
| **Hardware Capex / $\text{tCO}_2\text{e}$** | — | **`USD 0.0217 / tCO2e`** |

![2D Inverse-Plume Localization](figures/fig1_localization_map.png)

![Upwind-Gated Drift Cancellation](figures/fig2_drift_cancellation.png)

---

## Open Bill of Materials (BOM)

| Component | Specification | Est. Unit Cost (USD) |
| --- | --- | ---: |
| MCU + Sub-GHz Radio | ESP32-C3 + SX1262 915/868 MHz LoRa module | $7.80 |
| $\text{CH}_4$ + Temp/RH Sensing | Figaro TGS2611-E00 + SHT31 + MOSFET heater gate | $12.40 |
| Solar Power Subsystem | 3 W 6 V PV panel + 18650 LiFePO4 + CN3791 MPPT | $8.10 |
| Enclosure & Passive Shield | IP65 UV housing + PTFE sintered membrane | $5.50 |
| **Per-Node Subtotal (x6 = $202.80)** | **Autonomous LoRa perimeter node** | **$33.80 / node** |
| **Central Wind Mast + Gateway** | **Anemometer/vane + LoRa-to-MQTT bridge** | **$32.20 (pilot total: $235)** |

---

## Reproducing Locally

```bash
pip install -r requirements.txt
python plumemesh_sim.py
python test_plumemesh.py
```

`test_plumemesh.py` verifies forward plume physics (downwind positivity, upwind zero, flux linearity) and end-to-end requirements (>80% drift reduction, <8.0 m localization error, <15% flux error).

---

## Author & License

**Santiago Zazo** — Software Engineer, Systems/Network Specialist & Electronics/CS Educator (Junín, Buenos Aires, Argentina)
- GitHub: https://github.com/Eelprofesor14
- LinkedIn: https://www.linkedin.com/in/santiago-zazo
- Email: `szazo39@gmail.com`

Released under the [MIT License](LICENSE).

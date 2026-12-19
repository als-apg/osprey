schema: osprey.facility.facility_facts/3

# Example Research Facility

A fictional multi-purpose user facility bundled with OSPREY as its example.

These facts are read from this facility's build.

- Code: `erf`
- Channels: 4775
- Place levels: building, machine, row, sector, girder, rack

## Places

| Place | Level | Names | Devices |
|---|---|---|---|
| `BR` | machine | booster ring | BeamCurrentMonitor 1, BeamPositionMonitor 20, Dipole 25, HCorrector 16, Kicker 1, Quadrupole 34, ScreenDiagnostic 5, Septum 2, VCorrector 16 |
| `BTS` | machine | BTS, booster to storage, booster-to-storage transfer line, storage ring injection line | BeamCurrentMonitor 1, BeamPositionMonitor 6, Dipole 4, HCorrector 9, Quadrupole 11, ScreenDiagnostic 8, VCorrector 9 |
| `ES1` | machine | end station 1 | Detector 1, Stage 1 |
| `GTL` | machine | GTL, electron gun line, gun to linac, gun-to-linac line, injector front end | BeamCurrentMonitor 1, BeamPositionMonitor 2, BuckingCoil 2, ElectronGun 1, HCorrector 4, ScreenDiagnostic 2, Solenoid 3, SubHarmonicBuncher 2, VCorrector 4 |
| `HALL` | building | - | ElectronicsChassis 1, PowerSupply 1 |
| `HALL/ROW3` | row | - | ElectronicsChassis 1, PowerSupply 1 |
| `HALL/ROW3/RK07` | rack | - | PowerSupply 1 |
| `HALL/ROW3/RK08` | rack | - | ElectronicsChassis 1 |
| `LN` | machine | LN, injector linac, linac, linear accelerator | BeamCurrentMonitor 1, BeamPositionMonitor 2, BunchingCavity 1, HCorrector 2, Quadrupole 2, RadioFrequency 2, ScreenDiagnostic 2, Solenoid 4, TravellingWaveCavity 2, VCorrector 2 |
| `LTB` | machine | LTB, booster injection line, linac to booster, linac-to-booster line | BeamCurrentMonitor 1, BeamPositionMonitor 6, Dipole 4, HCorrector 2, Quadrupole 9, ScreenDiagnostic 5, VCorrector 7 |
| `SR` | machine | storage ring | AcceleratingCavity 2, AirHandler 5, Aperture 9, BeamCurrentMonitor 1, BeamLossMonitor 8, BeamPositionMonitor 72, Dipole 36, Gauge 29, HCorrector 72, HarmonicCavity 3, InsertionDevice 14, Modulator 2, PhotonShutter 56, Pump 72, Quadrupole 72, Septum 2, Sextupole 96, TemperatureSensor 190, VCorrector 72, Valve 24 |
| `SR/SECT1` | sector | - | AirHandler 1, Aperture 4, BeamLossMonitor 2, BeamPositionMonitor 6, Dipole 3, Gauge 3, HCorrector 6, Pump 6, Quadrupole 6, Septum 2, Sextupole 8, TemperatureSensor 1, VCorrector 6, Valve 2 |
| `SR/SECT10` | sector | - | BeamLossMonitor 2, BeamPositionMonitor 6, Dipole 3, Gauge 2, HCorrector 6, InsertionDevice 1, PhotonShutter 3, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 20, VCorrector 6, Valve 2 |
| `SR/SECT11` | sector | - | AcceleratingCavity 2, BeamPositionMonitor 6, Dipole 3, Gauge 3, HCorrector 6, InsertionDevice 2, PhotonShutter 6, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 21, VCorrector 6, Valve 2 |
| `SR/SECT12` | sector | - | AirHandler 1, Aperture 1, BeamPositionMonitor 6, Dipole 3, Gauge 2, HCorrector 6, InsertionDevice 1, PhotonShutter 6, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 21, VCorrector 6, Valve 2 |
| `SR/SECT2` | sector | - | Aperture 1, BeamPositionMonitor 6, Dipole 3, Gauge 2, HCorrector 6, HarmonicCavity 3, InsertionDevice 1, PhotonShutter 2, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 20, VCorrector 6, Valve 2 |
| `SR/SECT3` | sector | - | AirHandler 1, Aperture 3, BeamPositionMonitor 6, Dipole 3, Gauge 3, HCorrector 6, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 1, VCorrector 6, Valve 2 |
| `SR/SECT3/G2` | girder | - | - |
| `SR/SECT4` | sector | - | AirHandler 1, BeamLossMonitor 2, BeamPositionMonitor 6, Dipole 3, Gauge 3, HCorrector 6, InsertionDevice 2, PhotonShutter 2, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 2, VCorrector 6, Valve 2 |
| `SR/SECT5` | sector | - | BeamPositionMonitor 6, Dipole 3, Gauge 2, HCorrector 6, InsertionDevice 1, PhotonShutter 11, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 20, VCorrector 6, Valve 2 |
| `SR/SECT6` | sector | - | AirHandler 1, BeamPositionMonitor 6, Dipole 3, Gauge 3, HCorrector 6, InsertionDevice 2, PhotonShutter 6, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 21, VCorrector 6, Valve 2 |
| `SR/SECT7` | sector | - | BeamLossMonitor 2, BeamPositionMonitor 6, Dipole 3, Gauge 2, HCorrector 6, InsertionDevice 2, PhotonShutter 6, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 21, VCorrector 6, Valve 2 |
| `SR/SECT8` | sector | - | BeamPositionMonitor 6, Dipole 3, Gauge 2, HCorrector 6, InsertionDevice 1, PhotonShutter 10, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 21, VCorrector 6, Valve 2 |
| `SR/SECT9` | sector | - | BeamPositionMonitor 6, Dipole 3, Gauge 2, HCorrector 6, InsertionDevice 1, PhotonShutter 4, Pump 6, Quadrupole 6, Sextupole 8, TemperatureSensor 21, VCorrector 6, Valve 2 |

Devices in no place: Circuit 1, ControlApplication 1, ElectronicsChassis 2, Host 1, NetworkSwitch 1, Quadrupole 1, TimingChannel 1, UtilityLoop 1.

## Models

| Model | Engine | Served | Solve |
|---|---|---|---|
| `BR` | pyat | yes | periodic |
| `BTS` | pyat | no | single_pass |
| `LTB` | pyat | no | single_pass |
| `SR` | pyat | yes | periodic |
| `texture` | texture | yes | - |

## Device classes

| Class | Devices | Aliases | Groups |
|---|---|---|---|
| AcceleratingCavity | 2 | RF cavity, accelerating cavity, cavity | `SR/RF` |
| AirHandler | 5 | AHU, air handler, air handling unit | `SR/ENV` |
| Aperture | 9 | aperture, collimator, scraper | `SR/SCRAPER` |
| BeamCurrentMonitor | 6 | BC, BCM, beam current monitor, current monitor | `BR/DIAG`, `BTS/ICT`, `GTL/ICT`, `LN/ICT`, `LTB/ICT`, `SR/DIAG` |
| BeamLossMonitor | 8 | BLM, LM, beam loss monitor, loss monitor | `SR/DIAG` |
| BeamPositionMonitor | 108 | BPM, PM, beam position monitor, position monitor, position pickup | `BR/BPM`, `BR/DIAG`, `BTS/BPM`, `BTS/DIAG`, `GTL/BPM`, `LN/BPM`, `LTB/BPM`, `SR/BPM`, `SR/DIAG`, `SR/VS03` |
| BuckingCoil | 2 | - | `GTL/BC` |
| BunchingCavity | 1 | - | `LN/BUNCHER` |
| Circuit | 1 | - | - |
| ControlApplication | 1 | - | - |
| Detector | 1 | MCA, detector, multichannel analyzer | `ES1/MCA` |
| Dipole | 69 | bend, bend magnet, bending magnet, dipole, dipole magnet | `BR/DIPOLE`, `BR/DIPOLE-RAMP`, `BR/MAG`, `BTS/DIPOLE`, `LTB/DIPOLE`, `SR/DIPOLE`, `SR/MAG` |
| ElectronGun | 1 | - | `GTL/EGUN` |
| ElectronicsChassis | 3 | - | - |
| Gauge | 29 | gauge, pressure gauge, vacuum gauge | `SR/VAC` |
| HCorrector | 105 | HCOR, HCorrector, horizontal corrector, horizontal orbit corrector, horizontal steering magnet | `BR/HCM`, `BR/MAG`, `BTS/HCM`, `BTS/MAG`, `GTL/HCM`, `LN/HCM`, `LTB/HCM`, `SR/HCM`, `SR/MAG` |
| HarmonicCavity | 3 | bunch lengthening cavity, harmonic cavity, third harmonic cavity | `SR/HC` |
| Host | 1 | - | - |
| InsertionDevice | 14 | EPU, ID, insertion device, undulator, wiggler | `SR/ID` |
| Kicker | 1 | extraction kicker, injection kicker, kicker, kicker magnet, pulsed kicker | `BR/KICKER` |
| Modulator | 2 | - | `SR/RF` |
| NetworkSwitch | 1 | - | - |
| PhotonShutter | 56 | beamline shutter, front-end shutter, photon shutter | `SR/FE` |
| PowerSupply | 1 | - | - |
| Pump | 72 | ion pump, pump, vacuum pump | `SR/VAC`, `SR/VS03` |
| Quadrupole | 129 | defocusing magnet, focusing magnet, quad, quadrupole, quadrupole magnet | `BR/MAG`, `BR/QD`, `BR/QD-RAMP`, `BR/QF`, `BR/QF-RAMP`, `BTS/MAG`, `BTS/QD`, `BTS/QF`, `LN/QD`, `LN/QF`, `LTB/QD`, `LTB/QF`, `SR/MAG`, `SR/QD`, `SR/QF`, `SR/QFA`, `SR/VS03` |
| RadioFrequency | 2 | RF, radio frequency, radiofrequency | `LN/MASTER`, `LN/WATER` |
| ScreenDiagnostic | 22 | profile screen, screen, viewer | `BR/TV`, `BTS/PADDLES`, `BTS/TV`, `GTL/TV`, `LN/TV`, `LTB/TV` |
| Septum | 4 | extraction septum, injection septum, septum, septum magnet | `BR/SEPTUM`, `SR/SEPTUM` |
| Sextupole | 96 | sext, sextupole | `SR/MAG`, `SR/SD`, `SR/SF`, `SR/SHD`, `SR/SHF` |
| Solenoid | 7 | axial focusing magnet, solenoid, solenoid magnet | `GTL/SOL`, `LN/SOL` |
| Stage | 1 | motor stage, sample stage, stage | `ES1/STAGE` |
| SubHarmonicBuncher | 2 | - | `GTL/SHB` |
| TemperatureSensor | 190 | TC, temperature sensor, thermocouple | `SR/ENV`, `SR/TC` |
| TimingChannel | 1 | - | - |
| TravellingWaveCavity | 2 | - | `LN/ACC` |
| UtilityLoop | 1 | - | - |
| VCorrector | 110 | VCOR, VCorrector, vertical corrector, vertical orbit corrector, vertical steering magnet | `BR/MAG`, `BR/VCM`, `BTS/MAG`, `BTS/VCM`, `GTL/VCM`, `LN/VCM`, `LTB/VCM`, `SR/MAG`, `SR/VCM` |
| Valve | 24 | BV, FV, beamline valve, fast valve, gate valve, isolation valve, valve | `SR/VAC` |

## Channels

A channel is found through its device (by class, place, group or name), then by its signal on that device, then by its role: a setpoint is written and its pair is the readback that reports it.

Roles: readback 4094, setpoint 681 (651 paired with a readback)

| Signal | Channels | Roles | Meaning |
|---|---|---|---|
| `acquire_command` | 1 | setpoint 1 | Command that starts one acquisition of a detector. |
| `acquire_status` | 1 | readback 1 | Whether an acquisition runs. |
| `beam_intensity_readback` | 6 | readback 6 | Scalar beam intensity or charge readback (e.g. BPM .VAL). |
| `beam_lifetime_readback` | 1 | readback 1 | Measured lifetime readback of the stored beam. |
| `blade_position_readback` | 9 | readback 9 | Measured insertion of a scraper blade into the beam aperture. |
| `blade_position_setpoint` | 9 | setpoint 9 | Commanded insertion of a scraper blade into the beam aperture. |
| `bpm_sum_readback` | 16 | readback 16 | BPM sum-signal readback (intensity proxy from button electrodes). |
| `coolant_flow_readback` | 3 | readback 3 | Measured cooling-water flow through a device. |
| `counts_readback` | 1 | readback 1 | Total counts a detector recorded in its last acquisition. |
| `current_golden_readback` | 348 | readback 348 | Stored "golden" current setpoint reference for a powered device. |
| `current_readback` | 538 | readback 538 | Measured current value read back from a powered device. |
| `current_setpoint` | 466 | setpoint 466 | Commanded current value sent to a powered device. |
| `dose_rate_readback` | 24 | readback 24 | Measured radiation dose rate. |
| `fault_status` | 304 | readback 304 | Generic device fault flag readback. |
| `frequency_readback` | 2 | readback 2 | Measured frequency. |
| `frequency_setpoint` | 2 | setpoint 2 | Commanded frequency. |
| `gap_readback` | 14 | readback 14 | Measured magnetic gap of an insertion device. |
| `gap_setpoint` | 14 | setpoint 14 | Commanded magnetic gap of an insertion device. |
| `gun_voltage_readback` | 1 | readback 1 | High-voltage readback from an electron gun HVPS (measured kV). |
| `gun_voltage_setpoint` | 1 | setpoint 1 | High-voltage setpoint for an electron gun or its HVPS (preset demand, kV). |
| `interlock_status` | 43 | readback 43 | Generic interlock readback (active / cleared). |
| `lamp_status` | 21 | readback 21 | Illumination-lamp on/off state readback. |
| `local_mode_status` | 14 | readback 14 | Local-vs-remote control-mode readback. |
| `move_command` | 1 | setpoint 1 | Command that starts a move to the position setpoint. |
| `move_status` | 1 | readback 1 | Whether a move runs, has ended or failed. |
| `offset_readback` | 7 | readback 7 | Measured longitudinal offset (phase) of an insertion device's magnet rows. |
| `offset_setpoint` | 7 | setpoint 7 | Commanded longitudinal offset (phase) of an insertion device's magnet rows. |
| `operation_mode_status` | 1 | readback 1 | Current operating mode of the machine (e.g. user operation, machine development, shutdown). |
| `over_temperature_status` | 181 | readback 181 | Over-temperature fault flag readback. |
| `phase_readback` | 5 | readback 5 | Measured RF phase readback for an RF cavity. |
| `phase_setpoint` | 5 | setpoint 5 | Commanded RF phase setpoint for an RF cavity. |
| `position_offset` | 144 | readback 144 | Stored offset subtracted from a measured position. |
| `position_readback` | 1 | readback 1 | Measured position of a stage. |
| `position_setpoint` | 1 | setpoint 1 | Commanded position of a stage. |
| `position_x_golden_readback` | 72 | readback 72 | Golden-orbit horizontal-position reference readback. |
| `position_x_readback` | 108 | readback 108 | Horizontal beam position readback from a beam position monitor. |
| `position_y_golden_readback` | 72 | readback 72 | Golden-orbit vertical-position reference readback. |
| `position_y_readback` | 108 | readback 108 | Vertical beam position readback from a beam position monitor. |
| `power_on_command` | 7 | setpoint 7 | Commanded power on/off transition for a powered device. |
| `power_on_status` | 579 | readback 579 | Power-on (energised) state readback of a powered device. |
| `power_readback` | 7 | readback 7 | Measured power. |
| `pulse_waveform` | 1 | readback 1 | Sampled time trace of one output pulse of a pulsed device (e.g. a septum or kicker current pulse), read as an array of samples rather than a scalar. |
| `ramp_gain_readback` | 3 | readback 3 | Readback of the gain applied to a ramped power supply's ramp table. |
| `ramp_gain_setpoint` | 3 | setpoint 3 | Commanded gain that scales the whole energy-ramp table of a ramped power supply. |
| `ramp_offset_readback` | 3 | readback 3 | Readback of the offset applied to a ramped power supply's ramp table. |
| `ramp_offset_setpoint` | 3 | setpoint 3 | Commanded offset added to the whole energy-ramp table of a ramped power supply. |
| `ramping_status` | 47 | readback 47 | Ramping-in-progress readback. |
| `ready_status` | 394 | readback 394 | Device-ready handshake readback (interlocks satisfied, supplies up). |
| `reset_command` | 29 | setpoint 29 | Latching-fault reset command. |
| `rf_forward_power_readback` | 2 | readback 2 | RF forward power readback at an accelerating cavity input. |
| `rf_hv_readback` | 4 | readback 4 | RF / klystron high-voltage readback. |
| `rf_hv_setpoint` | 4 | setpoint 4 | RF / klystron high-voltage setpoint. |
| `rf_reflected_power_readback` | 2 | readback 2 | RF reflected power readback from an accelerating cavity. |
| `screen_in_command` | 21 | setpoint 21 | Commanded screen-insert transition. |
| `screen_in_status` | 21 | readback 21 | Screen-inserted state readback. |
| `spectrum_readback` | 1 | readback 1 | Counts per energy channel a detector recorded in its last acquisition. |
| `status` | 310 | readback 310 | Generic device status (on/off/fault/enabled/disabled). |
| `stop_command` | 1 | setpoint 1 | Command that ends a running move. |
| `temperature_limit_readback` | 181 | readback 181 | Temperature above which a device's over-temperature interlock trips. |
| `temperature_readback` | 200 | readback 200 | Measured temperature. |
| `temperature_setpoint` | 1 | setpoint 1 | Commanded temperature of a regulated loop (e.g. a cooling-water heater). |
| `thermal_status` | 3 | readback 3 | Thermal/over-temperature interlock flag readback. |
| `tuner_position_readback` | 5 | readback 5 | Measured tuner position. |
| `tuner_position_setpoint` | 5 | setpoint 5 | Commanded tuner position. |
| `vacuum_readback` | 101 | readback 101 | Vacuum pressure readback from a vacuum gauge or pump. |
| `valve_open_command` | 72 | readback 48, setpoint 24 | Commanded valve open/close transition. |
| `valve_position_readback` | 5 | readback 5 | Measured opening of a modulating valve, in percent. |
| `valve_status` | 48 | readback 48 | Open/closed/fault status readback for a beamline gate valve or fast valve. |
| `voltage_golden_readback` | 2 | readback 2 | Stored golden voltage reference. |
| `voltage_readback` | 76 | readback 76 | Measured voltage. |
| `voltage_setpoint` | 76 | setpoint 76 | Commanded voltage. |

5 channels carry no signal.

## Measurement models

| Model | View |
|---|---|
| `BR` | `data/pyaml/BR/configuration.yaml` |
| `SR` | `data/pyaml/SR/configuration.yaml` |

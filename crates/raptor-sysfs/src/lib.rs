//! Host counters and model lifetime management shared by the native clients.
pub mod amdgpu;
pub mod governor;

pub use self::{
    amdgpu::{cpu_info, discover_amd_gpu, host_memory, on_battery, physical_cores, CpuInfo, GpuDevice, GpuTelemetry, HostMemory},
    governor::{Admission, ModelResidencyState, ResidentModel, VramBudgetConfig, VramGovernor},
};

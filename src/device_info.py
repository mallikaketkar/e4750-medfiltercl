"""Print OpenCL platform and device details for the report's platform section."""
import pyopencl as cl


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def main() -> None:
    for platform in cl.get_platforms():
        print(f"Platform: {platform.name} ({platform.version})")
        for d in platform.get_devices():
            print(f"  Device:              {d.name}")
            print(f"  OpenCL version:      {d.version}")
            print(f"  Driver version:      {d.driver_version}")
            print(f"  Compute units:       {d.max_compute_units}")
            print(f"  Max clock:           {d.max_clock_frequency} MHz")
            print(f"  Global memory:       {fmt_bytes(d.global_mem_size)}")
            print(f"  Local memory:        {fmt_bytes(d.local_mem_size)}")
            print(f"  Constant memory:     {fmt_bytes(d.max_constant_buffer_size)}")
            print(f"  Max work-group size: {d.max_work_group_size}")
            print(f"  Max work-item sizes: {d.max_work_item_sizes}")


if __name__ == "__main__":
    main()

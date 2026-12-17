import ctypes as c
import uuid


def nvidia():
    # IDXGIFactory::EnumAdapters and IDXGIAdapter::GetDesc use DirectML device order.
    ptr = c.c_void_p
    def call(obj, slot, *types):
        address = c.cast(obj, c.POINTER(c.POINTER(ptr)))[0][slot]
        return c.WINFUNCTYPE(c.c_long, ptr, *types)(address)

    factory = ptr()
    iid = uuid.UUID("7b7166ec-21c7-44ae-b21a-c9ae321ae369").bytes_le
    if c.windll.dxgi.CreateDXGIFactory(iid, c.byref(factory)):
        raise RuntimeError("DXGI factory unavailable")
    for index in range(16):
        adapter = ptr()
        if call(factory, 7, c.c_uint, ptr)(factory, index, c.byref(adapter)):
            break
        desc = c.create_string_buffer(512)
        if call(adapter, 8, ptr)(adapter, desc) == 0:
            name = c.wstring_at(desc)
            if "NVIDIA" in name:
                return index, name
    raise RuntimeError("NVIDIA adapter unavailable")


if __name__ == "__main__":
    print(nvidia())

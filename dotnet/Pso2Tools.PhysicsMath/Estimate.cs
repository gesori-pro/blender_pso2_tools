using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Pso2Tools.PhysicsMath;

// Hardware instructions only. Contains no copied client code or memory reader.
public static class Estimate
{
    public static bool Supported => Sse.IsSupported;

    public static float Reciprocal(float value)
    {
        if (!Supported) throw new PlatformNotSupportedException("SSE reciprocal is required");
        return Sse.ReciprocalScalar(Vector128.CreateScalar(value)).ToScalar();
    }

    public static float ReciprocalSqrt(float value)
    {
        if (!Supported) throw new PlatformNotSupportedException("SSE reciprocal sqrt is required");
        return Sse.ReciprocalSqrtScalar(Vector128.CreateScalar(value)).ToScalar();
    }
}

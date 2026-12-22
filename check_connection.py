import requests

print("="*50)
print("   CONNECTION CHECKER")
print("="*50)

BASE = "http://localhost:8080"

# Check 1 — Health
print("\n1. Spring Boot backend:")
try:
    r = requests.get(f"{BASE}/api/health", timeout=5)
    print(f"   ✅ {r.text}")
except:
    print("   ❌ Not running — start Spring Boot in IntelliJ")

# Check 2 — Diagnose (real vs mock)
print("\n2. Model prediction (real vs mock):")
try:
    import struct, zlib
    def make_png():
        def chunk(t, d):
            c = zlib.crc32(t+d) & 0xffffffff
            return struct.pack('>I',len(d))+t+d+struct.pack('>I',c)
        sig  = b'\x89PNG\r\n\x1a\n'
        ihdr = chunk(b'IHDR', struct.pack('>IIBBBBB',10,10,8,2,0,0,0))
        raw  = b''.join(b'\x00'+b'\xff\x00\x00'*10 for _ in range(10))
        idat = chunk(b'IDAT', zlib.compress(raw))
        iend = chunk(b'IEND', b'')
        return sig+ihdr+idat+iend

    files  = {'image': ('test.png', make_png(), 'image/png')}
    data   = {'duration': '3 days', 'pain': '5', 'fever': 'No'}
    r = requests.post(f"{BASE}/api/diagnose",
                      files=files, data=data, timeout=30)
    result = r.json()
    disease    = result.get('disease','?')
    confidence = result.get('confidence', 0)
    print(f"   Disease   : {disease}")
    print(f"   Confidence: {confidence:.1f}%")
    if disease == 'eczema' and abs(confidence - 85.5) < 0.1:
        print("   ⚠️  MOCK model active — real model not loaded yet")
        print("   Fix: copy disease_model.pt to resources/models/")
    else:
        print("   ✅ REAL model is working!")

except Exception as e:
    print(f"   ❌ Error: {e}")

# Check 3 — Gemini API
print("\n3. Gemini API:")
try:
    r = requests.get(f"{BASE}/api/geocode?city=Mumbai", timeout=10)
    d = r.json()
    if d.get('status') == 'success':
        print(f"   ✅ Working — Mumbai: {d['lat']:.2f}, {d['lon']:.2f}")
    else:
        print(f"   ❌ Failed: {d}")
except Exception as e:
    print(f"   ❌ Error: {e}")

print("\n" + "="*50)
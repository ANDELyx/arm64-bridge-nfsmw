// Real Racing 3 1.1.12 adapter for the ARM32 -> ARM64 bridge (replaces jni_bridge.cpp, the NFS adapter,
// when the build is configured with -DBRIDGE_GAME=RR3).
//
// MainActivity's static initializer loads this library instead of the five ARM32 libraries. JNI_OnLoad
//   1. takes the Application's AssetManager (ActivityThread.currentApplication().getAssets()),
//   2. maps the guest libraries from assets/guest_libs/ into the guest address space and runs their
//      constructors in ARM32 load order (libfmodex, libstlport_shared, libcloudcellapi, libRealRacing3;
//      none of them exports JNI_OnLoad), and
//   3. registers the 50 Java native methods that a guest library exports (rr3_natives.inc, generated from
//      the game's classes.dex) on their classes; each forwards into its guest Java_* export.
// A native that no guest library exports (Amazon store, the old Google store, Http) stays unbound, as in the
// original process. Everything else (Dynarmic, ELF loader, libc/GL/OpenSL thunks, fake JNIEnv) is shared
// with the NFS adapter.

#include <jni.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#include "dynarmic_host.h"
#include "elf_loader.h"
#include "jni_fake_env.h"
#include "log_gate.h"

#define LOG_TAG "Arm32Bridge_RR3"
#include "bridge_log.h"

namespace cfg {
// Guest modules in ARM32 load (= constructor) order, as MainActivity loaded them. Disjoint reservations below
// the guest heap (0x50000000) that cover each PT_LOAD span (5.66 / 1.04 / 0.33 / 0.37 MiB). liblens_flare.so
// (the port's own lens flare library, loaded last by the original) runs its constructor after the game library:
// a thread waits for libRealRacing3.so in dl_iterate_phdr and patches the renderer's lens flare stub.
struct Module {
    const char* name;
    uint32_t base;
    uint32_t limit;
};
constexpr Module kModules[] = {
    {"libfmodex.so", 0x40800000, 0x40A00000},
    {"libstlport_shared.so", 0x40A00000, 0x40B00000},
    {"libcloudcellapi.so", 0x40B00000, 0x40C00000},
    {"libRealRacing3.so", 0x40000000, 0x40800000},
    {"liblens_flare.so", 0x40C00000, 0x40D00000},
};
constexpr const char* kGuestLibDir = "guest_libs/";
constexpr const char* kActivityClass = "com/firemint/realracing3/MainActivity";
}  // namespace cfg

namespace {
JavaVM* g_jvm = nullptr;
std::unique_ptr<DynarmicHost> g_host;
std::mutex g_boot_mutex;
jobject g_assets_ref = nullptr;  // the Application's AssetManager, kept for the process
AAssetManager* g_assets = nullptr;
}  // namespace

// Used by the shared thunks (thunk_manager.cpp, thunks_libc.cpp).
JavaVM* GetHostJavaVM() { return g_jvm; }
AAssetManager* BridgeAssetManager() { return g_assets; }

namespace {

void ClearException(JNIEnv* env) {
    if (env->ExceptionCheck()) {
        env->ExceptionDescribe();
        env->ExceptionClear();
    }
}

// ---------------------------------------------------------------------------
// Guest ELF images: whole assets read into memory (works for stored and compressed assets).
// ---------------------------------------------------------------------------
struct AssetImage {
    AAsset* asset = nullptr;
    const uint8_t* data = nullptr;
    size_t size = 0;

    AssetImage() = default;
    AssetImage(const AssetImage&) = delete;
    AssetImage& operator=(const AssetImage&) = delete;
    ~AssetImage() {
        if (asset) AAsset_close(asset);
    }

    bool Open(AAssetManager* manager, const std::string& path) {
        asset = AAssetManager_open(manager, path.c_str(), AASSET_MODE_BUFFER);
        if (!asset) {
            LOGE("guest library missing: assets/%s", path.c_str());
            return false;
        }
        data = static_cast<const uint8_t*>(AAsset_getBuffer(asset));
        size = static_cast<size_t>(AAsset_getLength(asset));
        if (!data || size < 52) {
            LOGE("guest library unreadable: assets/%s (size %zu)", path.c_str(), size);
            return false;
        }
        LOGI("guest library assets/%s: %zu bytes", path.c_str(), size);
        return true;
    }
};

// ActivityThread.currentApplication().getAssets(); the Application exists before MainActivity is loaded.
jobject CurrentAssetManager(JNIEnv* env) {
    jclass thread = env->FindClass("android/app/ActivityThread");
    if (!thread) { ClearException(env); return nullptr; }
    jmethodID current = env->GetStaticMethodID(thread, "currentApplication", "()Landroid/app/Application;");
    if (!current) { ClearException(env); env->DeleteLocalRef(thread); return nullptr; }
    jobject app = env->CallStaticObjectMethod(thread, current);
    env->DeleteLocalRef(thread);
    if (env->ExceptionCheck() || !app) { ClearException(env); return nullptr; }
    jclass context = env->FindClass("android/content/Context");
    jmethodID get_assets = context ? env->GetMethodID(context, "getAssets", "()Landroid/content/res/AssetManager;") : nullptr;
    if (!get_assets) {
        ClearException(env);
        if (context) env->DeleteLocalRef(context);
        env->DeleteLocalRef(app);
        return nullptr;
    }
    jobject assets = env->CallObjectMethod(app, get_assets);
    env->DeleteLocalRef(context);
    env->DeleteLocalRef(app);
    if (env->ExceptionCheck()) { ClearException(env); return nullptr; }
    return assets;
}

// ---------------------------------------------------------------------------
// Forwarded natives: Java method -> guest Java_* export in a named module (table: rr3_natives.inc).
// ---------------------------------------------------------------------------
struct GuestEntry {
    const char* module;
    const char* symbol;
};
struct NativeTable {
    const char* cls;
    const JNINativeMethod* methods;
    jint count;
};

#define RR3_NATIVES_PART 1
#include "rr3_natives.inc"
#undef RR3_NATIVES_PART

uint32_t g_entry[kNativeCount] = {};

[[noreturn]] void GuestFailed(const char* where) {
    logs::Abort(LOG_TAG, "ARM32 guest failed in %s; the bridge cannot continue", where);
}

// One Java -> guest transition: a guest local-reference frame, the guest JNIEnv*, the receiver (jobject or
// jclass) and the remaining ARM32 argument words in order (AAPCS soft-float: floats travel as core words;
// 64-bit values start on an even register / 8-byte stack slot).
class GuestCall {
public:
    GuestCall(JNIEnv* env, jobject receiver)
        : m_valid(g_host && !g_host->HasFailed() && m_jni.BeginNativeCall(env)) {
        if (m_valid) m_args = {m_jni.EnvTableGuestAddr(), m_jni.AddObjectRef(receiver)};
    }
    ~GuestCall() {
        if (m_valid) m_jni.EndNativeCall();
    }
    GuestCall(const GuestCall&) = delete;
    GuestCall& operator=(const GuestCall&) = delete;

    GuestCall& Int(jint value) { m_args.push_back(static_cast<uint32_t>(value)); return *this; }
    GuestCall& Bool(jboolean value) { m_args.push_back(value ? 1u : 0u); return *this; }
    GuestCall& Float(jfloat value) {
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        m_args.push_back(bits);
        return *this;
    }
    GuestCall& Long(jlong value) {
        if (m_args.size() & 1u) m_args.push_back(0);  // register r3 / stack word skipped for alignment
        const uint64_t bits = static_cast<uint64_t>(value);
        m_args.push_back(static_cast<uint32_t>(bits));
        m_args.push_back(static_cast<uint32_t>(bits >> 32));
        return *this;
    }
    GuestCall& Object(jobject value) {
        m_args.push_back(m_valid && value ? m_jni.AddObjectRef(value) : 0);
        return *this;
    }

    uint32_t Run(unsigned id) {
        if (!m_valid || !g_entry[id]) {
            LOGE("guest native unavailable: %s", kGuestEntries[id].symbol);
            return 0;
        }
        const uint32_t result = g_host->RunFunction(g_entry[id], m_args);
        if (g_host->HasFailed() || m_jni.HasFailed()) GuestFailed(kGuestEntries[id].symbol);
        return result;
    }

private:
    FakeJniEnv& m_jni = FakeJniEnv::Instance();
    bool m_valid;
    std::vector<uint32_t> m_args;
};

template <typename T>
inline void PushArg(GuestCall& call, T value) {
    if constexpr (std::is_pointer_v<T>) call.Object(value);          // jobject, jstring, arrays, ByteBuffer...
    else if constexpr (std::is_same_v<T, jboolean>) call.Bool(value);
    else if constexpr (std::is_same_v<T, jfloat>) call.Float(value);
    else if constexpr (std::is_same_v<T, jlong>) call.Long(value);
    else call.Int(static_cast<jint>(value));                          // jint, jbyte, jchar, jshort
}

// The host function ART calls for a registered native: it has the Java signature's own C types, converts every
// argument and runs guest export Id.
template <unsigned Id, typename R, typename Self, typename... Args>
R Forward(JNIEnv* env, Self self, Args... args) {
    GuestCall call(env, self);
    (PushArg(call, args), ...);
    const uint32_t result = call.Run(Id);
    if constexpr (!std::is_void_v<R>) return static_cast<R>(result);
}

// FMOD Ex Java output (org.fmod.FMODAudioDevice). fmodProcess mixes into a direct ByteBuffer that Java
// allocated, i.e. host memory the guest cannot address. The guest gets a direct buffer over an arena scratch
// block of the same capacity and the mixed PCM is copied into the Java buffer after the call. One scratch
// block and one global buffer reference per capacity, reused for every audio period (same scheme as the NFS
// adapter). The first calls of both natives are logged to show which audio path the game really uses.
struct FmodScratch {
    jlong capacity = 0;
    uint32_t guest = 0;
    jobject buffer = nullptr;
};
std::mutex g_fmod_mutex;
FmodScratch g_fmod_scratch;
std::atomic<int> g_fmod_logged{0};

jint N_FmodGetInfo(JNIEnv* env, jobject self, jint what) {
    const jint value = static_cast<jint>(GuestCall(env, self).Int(what).Run(kFMODAudioDevice_fmodGetInfo));
    if (g_fmod_logged.fetch_add(1) < 32) LOGI("fmodGetInfo(%d) = %d", what, value);
    return value;
}

jint N_FmodProcess(JNIEnv* env, jobject self, jobject buffer) {
    if (!g_host) return 0;
    void* host_pcm = buffer ? env->GetDirectBufferAddress(buffer) : nullptr;
    const jlong capacity = buffer ? env->GetDirectBufferCapacity(buffer) : -1;
    if (!host_pcm || capacity <= 0 || capacity > (1 << 22)) {
        LOGE("fmodProcess: unusable Java buffer address=%p capacity=%lld", host_pcm, static_cast<long long>(capacity));
        return 0;
    }
    std::lock_guard lock(g_fmod_mutex);
    if (g_fmod_scratch.capacity != capacity) {
        if (g_fmod_scratch.buffer) env->DeleteGlobalRef(g_fmod_scratch.buffer);
        if (g_fmod_scratch.guest) g_host->GuestFree(g_fmod_scratch.guest);
        g_fmod_scratch = {};
        const uint32_t guest = g_host->GuestAlloc(static_cast<size_t>(capacity), 16);
        jobject local = guest ? env->NewDirectByteBuffer(g_host->GetGuestMemoryBase() + guest, capacity) : nullptr;
        if (!local) {
            if (guest) g_host->GuestFree(guest);
            LOGE("fmodProcess: guest scratch allocation failed (%lld bytes)", static_cast<long long>(capacity));
            return 0;
        }
        g_fmod_scratch = {capacity, guest, env->NewGlobalRef(local)};
        env->DeleteLocalRef(local);
        LOGI("fmodProcess: guest scratch 0x%08X, %lld bytes", guest, static_cast<long long>(capacity));
    }
    const jint rc = static_cast<jint>(GuestCall(env, self).Object(g_fmod_scratch.buffer).Run(kFMODAudioDevice_fmodProcess));
    memcpy(host_pcm, g_host->GetGuestMemoryBase() + g_fmod_scratch.guest, static_cast<size_t>(capacity));
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1) < 8) LOGI("fmodProcess -> %d (%lld bytes)", rc, static_cast<long long>(capacity));
    return rc;
}

#define RR3_NATIVES_PART 2
#include "rr3_natives.inc"
#undef RR3_NATIVES_PART

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
bool BootGuest(JNIEnv* env) {
    std::lock_guard lock(g_boot_mutex);
    if (g_host) return true;

    jobject local_assets = CurrentAssetManager(env);
    if (!local_assets) {
        LOGE("guest boot refused: no AssetManager (ActivityThread.currentApplication)");
        return false;
    }
    g_assets_ref = env->NewGlobalRef(local_assets);
    env->DeleteLocalRef(local_assets);
    g_assets = AAssetManager_fromJava(env, g_assets_ref);
    if (!g_assets) {
        LOGE("guest boot refused: AAssetManager_fromJava failed");
        return false;
    }

    std::vector<std::unique_ptr<AssetImage>> files;
    std::vector<GuestModuleImage> images;
    for (const auto& module : cfg::kModules) {
        auto file = std::make_unique<AssetImage>();
        if (!file->Open(g_assets, std::string(cfg::kGuestLibDir) + module.name)) return false;
        images.push_back({module.name, file->data, file->size, module.base, module.limit});
        files.push_back(std::move(file));
    }

    auto host = std::make_unique<DynarmicHost>();
    if (!host->Initialize(false) || !host->RunSelfChecks()) {
        LOGE("Dynarmic host initialization or self-check failed");
        return false;
    }
    g_host = std::move(host);
    FakeJniEnv& jni = FakeJniEnv::Instance();
    jni.SetJavaVM(g_jvm);
    if (!jni.Init(*g_host) || !jni.RunSelfChecks()) GuestFailed("FakeJniEnv initialization");
    jni.AttachHostEnv(env);

    // Relocate all images, then run their constructors in load order.
    if (!g_host->LoadModulesFromMemory(images)) GuestFailed("guest module loading");
    files.clear();  // the images now live in the guest arena

    unsigned missing = 0;
    for (unsigned id = 0; id < kNativeCount; ++id) {
        g_entry[id] = g_host->FindLibrarySymbol(kGuestEntries[id].module, kGuestEntries[id].symbol);
        if (!g_entry[id]) {
            LOGE("guest export not found: %s in %s", kGuestEntries[id].symbol, kGuestEntries[id].module);
            ++missing;
        }
    }
    LOGI("ARM32 guest ready: %zu modules, %u natives forwarded (%u missing)", std::size(cfg::kModules),
         static_cast<unsigned>(kNativeCount), missing);
    return true;
}

// A class that cannot be found or registered stays unbound (its natives throw UnsatisfiedLinkError when called,
// as the declared-but-unexported ones do in the original); it does not stop the boot.
unsigned RegisterAllNatives(JNIEnv* env) {
    unsigned registered = 0;
    for (const auto& table : kTables) {
        jclass cls = env->FindClass(table.cls);
        if (!cls) {
            ClearException(env);
            LOGE("class not found: %s", table.cls);
            continue;
        }
        if (env->RegisterNatives(cls, table.methods, table.count) != JNI_OK) {
            ClearException(env);
            LOGE("RegisterNatives failed for %s", table.cls);
        } else {
            LOGI("registered %d natives on %s", table.count, table.cls);
            registered += static_cast<unsigned>(table.count);
        }
        env->DeleteLocalRef(cls);
    }
    return registered;
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
    g_jvm = vm;
    JNIEnv* env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) return JNI_ERR;
    LOGI("JNI_OnLoad: arm64 host for the ARM32 Real Racing 3 guest");

    jclass activity = env->FindClass(cfg::kActivityClass);
    if (!activity) {
        ClearException(env);
        LOGE("class not found: %s", cfg::kActivityClass);
        return JNI_ERR;
    }
    FakeJniEnv::Instance().SetJavaVM(vm);
    if (!FakeJniEnv::Instance().CacheClassLoader(env, activity)) {
        LOGE("could not cache the application class loader");
        return JNI_ERR;
    }
    env->DeleteLocalRef(activity);

    if (!BootGuest(env)) return JNI_ERR;
    const unsigned registered = RegisterAllNatives(env);
    LOGI("%u natives registered", registered);
    return registered ? JNI_VERSION_1_6 : JNI_ERR;
}

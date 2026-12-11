import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

val litertNativeAar by configurations.creating {
    isCanBeConsumed = false
    isCanBeResolved = true
}
val litertGpuAar by configurations.creating {
    isCanBeConsumed = false
    isCanBeResolved = true
}
val litertNativeDirectory = layout.buildDirectory.dir("generated/litertNative")
val litertNativeArchive = providers.provider {
    zipTree(litertNativeAar.singleFile)
}
val litertGpuArchive = providers.provider {
    zipTree(litertGpuAar.singleFile)
}
val extractLiteRtNative by tasks.registering(Copy::class) {
    from(litertNativeArchive) {
        include("jni/arm64-v8a/libLiteRt.so", "jni/x86_64/libLiteRt.so")
    }
    into(litertNativeDirectory)
}
val extractLiteRtGpu by tasks.registering(Copy::class) {
    from(litertGpuArchive) {
        include(
            "jni/arm64-v8a/libLiteRtClGlAccelerator.so",
            "jni/x86_64/libLiteRtClGlAccelerator.so",
        )
    }
    into(litertNativeDirectory)
}

android {
    namespace = "vn.edu.hust.moceir"
    compileSdk = 35
    ndkVersion = "30.0.16248370"

    defaultConfig {
        applicationId = "vn.edu.hust.moceir"
        minSdk = 29
        targetSdk = 35
        versionCode = 3
        versionName = "1.2"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        // Galaxy S24+ uses arm64. x86_64 allows testing on an Android emulator.
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") }
        externalNativeBuild {
            cmake {
                arguments += "-DLITERT_LIBRARY_DIR=${litertNativeDirectory.get().asFile}/jni"
            }
        }
    }

    buildFeatures { compose = true }
    sourceSets.getByName("main").jniLibs.srcDir(litertNativeDirectory.map { it.dir("jni") })
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "4.1.2"
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    androidResources {
        noCompress += listOf("onnx", "data", "tflite")
    }
    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

dependencies {
    litertNativeAar("com.google.ai.edge.litert:litert:2.4.1@aar")
    litertGpuAar("com.google.ai.edge.litert:litert-gpu:2.4.1@aar")
    implementation(platform("androidx.compose:compose-bom:2025.04.01"))
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.9.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("com.microsoft.onnxruntime:onnxruntime-android:1.27.0")
}

tasks.configureEach {
    if (name.startsWith("configureCMake") ||
        (name.startsWith("merge") && name.endsWith("JniLibFolders"))) {
        dependsOn(extractLiteRtNative, extractLiteRtGpu)
    }
}

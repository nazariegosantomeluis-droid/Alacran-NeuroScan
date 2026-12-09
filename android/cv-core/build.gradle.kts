// Núcleo de posprocesamiento en Kotlin puro (JVM), sin dependencias de Android.
// La app lo incluye como módulo; aquí se prueba con JUnit contra salidas de Python.
plugins {
    kotlin("jvm") version "2.0.21"
}

repositories { mavenCentral() }

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
    testImplementation(kotlin("test"))
}

kotlin { jvmToolchain(21) }

tasks.test {
    useJUnitPlatform()
    testLogging { events("passed", "failed"); showStandardStreams = false }
}

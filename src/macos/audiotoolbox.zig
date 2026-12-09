//! Minimal AudioToolbox bindings for 64-bit macOS (Apple Silicon).
//! Replaces build-time C header translation after Zig 0.18 removed `addTranslateC`.
const builtin = @import("builtin");

comptime {
    std.debug.assert(builtin.target.os.tag == .macos);
    std.debug.assert(builtin.target.cpu.arch == .aarch64);
}

const std = @import("std");

pub const UInt32 = u32;
pub const OSStatus = i32;
pub const OSType = u32;
pub const AudioFormatID = UInt32;
pub const AudioFormatFlags = UInt32;
pub const AudioUnitRenderActionFlags = UInt32;
pub const AudioUnitPropertyID = UInt32;
pub const AudioUnitScope = UInt32;
pub const AudioUnitElement = UInt32;

pub const OpaqueAudioComponent = opaque {};
pub const AudioComponent = ?*OpaqueAudioComponent;
pub const ComponentInstanceRecord = opaque {};
pub const AudioComponentInstance = ?*ComponentInstanceRecord;
pub const AudioUnit = AudioComponentInstance;
pub const AudioTimeStamp = opaque {};

pub const kAudio_ParamError: OSStatus = -50;
pub const kAudioFormatLinearPCM: AudioFormatID = 0x6c70636d; // 'lpcm'
pub const kAudioFormatFlagIsFloat: AudioFormatFlags = 1;
pub const kAudioFormatFlagIsPacked: AudioFormatFlags = 8;
pub const kAudioUnitType_Output: OSType = 0x61756f75; // 'auou'
pub const kAudioUnitSubType_DefaultOutput: OSType = 0x64656620; // 'def '
pub const kAudioUnitManufacturer_Apple: OSType = 0x6170706c; // 'appl'
pub const kAudioUnitScope_Input: AudioUnitScope = 1;
pub const kAudioUnitProperty_StreamFormat: AudioUnitPropertyID = 8;
pub const kAudioUnitProperty_SetRenderCallback: AudioUnitPropertyID = 23;

pub const AudioComponentDescription = extern struct {
    componentType: OSType = 0,
    componentSubType: OSType = 0,
    componentManufacturer: OSType = 0,
    componentFlags: UInt32 = 0,
    componentFlagsMask: UInt32 = 0,
};

pub const AudioStreamBasicDescription = extern struct {
    mSampleRate: f64 = 0,
    mFormatID: AudioFormatID = 0,
    mFormatFlags: AudioFormatFlags = 0,
    mBytesPerPacket: UInt32 = 0,
    mFramesPerPacket: UInt32 = 0,
    mBytesPerFrame: UInt32 = 0,
    mChannelsPerFrame: UInt32 = 0,
    mBitsPerChannel: UInt32 = 0,
    mReserved: UInt32 = 0,
};

pub const AudioBuffer = extern struct {
    mNumberChannels: UInt32 = 0,
    mDataByteSize: UInt32 = 0,
    mData: ?*anyopaque = null,
};

pub const AudioBufferList = extern struct {
    mNumberBuffers: UInt32 = 0,
    mBuffers: [1]AudioBuffer = .{.{}},
};

pub const AURenderCallback = *const fn (
    inRefCon: ?*anyopaque,
    ioActionFlags: [*c]AudioUnitRenderActionFlags,
    inTimeStamp: ?*const AudioTimeStamp,
    inBusNumber: UInt32,
    inNumberFrames: UInt32,
    ioData: [*c]AudioBufferList,
) callconv(.c) OSStatus;

pub const AURenderCallbackStruct = extern struct {
    inputProc: ?AURenderCallback = null,
    inputProcRefCon: ?*anyopaque = null,
};

pub extern "c" fn AudioComponentFindNext(
    inComponent: AudioComponent,
    inDesc: *const AudioComponentDescription,
) AudioComponent;

pub extern "c" fn AudioComponentInstanceNew(
    inComponent: AudioComponent,
    outInstance: *AudioComponentInstance,
) OSStatus;

pub extern "c" fn AudioComponentInstanceDispose(inInstance: AudioComponentInstance) OSStatus;
pub extern "c" fn AudioUnitInitialize(inUnit: AudioUnit) OSStatus;
pub extern "c" fn AudioUnitUninitialize(inUnit: AudioUnit) OSStatus;

pub extern "c" fn AudioUnitSetProperty(
    inUnit: AudioUnit,
    inID: AudioUnitPropertyID,
    inScope: AudioUnitScope,
    inElement: AudioUnitElement,
    inData: ?*const anyopaque,
    inDataSize: UInt32,
) OSStatus;

pub extern "c" fn AudioOutputUnitStart(ci: AudioUnit) OSStatus;
pub extern "c" fn AudioOutputUnitStop(ci: AudioUnit) OSStatus;

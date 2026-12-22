//
//  CameraPreview.swift
//  Gilnun
//
//  Created by JoMinHui on 4/10/26.
//

import SwiftUI
import AVFoundation

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.backgroundColor = .black
        view.clipsToBounds = true
        view.previewLayer.videoGravity = .resizeAspectFill
        view.previewLayer.session = session
        return view
    }

    func updateUIView(_ previewView: PreviewView, context: Context) {
        if previewView.previewLayer.videoGravity != .resizeAspectFill {
            previewView.previewLayer.videoGravity = .resizeAspectFill
        }
        // Only assign `session` when it actually differs: re-setting the same AVCaptureSession
        // tears down and recreates the preview AVCaptureConnection.
        if previewView.previewLayer.session !== session {
            previewView.previewLayer.session = session
        } else if previewView.previewLayer.connection == nil, !session.inputs.isEmpty {
            previewView.previewLayer.session = nil
            previewView.previewLayer.session = session
        }
    }

    static func dismantleUIView(_ previewView: PreviewView, coordinator: ()) {
        previewView.previewLayer.session = nil
    }
}

final class PreviewView: UIView {
    override class var layerClass: AnyClass {
        AVCaptureVideoPreviewLayer.self
    }

    var previewLayer: AVCaptureVideoPreviewLayer {
        layer as! AVCaptureVideoPreviewLayer
    }
}
